"""Embeds the chunks of a repository (sliding windows or functions, see
chunking.py) and caches them on disk.

An index is reused as long as the repository commit, the embedding model and
every chunking/embedding setting are the same; otherwise it is rebuilt.
"""

import hashlib
import json
import time
from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

import config
import ollama_client
from chunking import Chunk, chunk_repository
from common import safe_name
from repos import head_commit, repo_path


@dataclass
class Index:
    repo: str
    embedding_model: str
    chunks: list[Chunk]
    vectors: np.ndarray  # (n_chunks, dim), L2-normalized

    def search(self, query_vector: list[float], top_k: int) -> list[tuple[Chunk, float]]:
        """Exact cosine-similarity search (the same result as a FAISS flat index)."""
        query = _normalize(np.asarray(query_vector, dtype=np.float32)[None, :])[0]
        scores = self.vectors @ query
        order = np.argsort(-scores)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in order]


def prefixes(embedding_model: str) -> dict:
    family = embedding_model.split(":", 1)[0].rsplit("/", 1)[-1]
    return config.EMBED_PREFIXES.get(family, {"query": "", "document": ""})


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def _fingerprint(repo: str, embedding_model: str) -> dict:
    if not (repo_path(repo) / ".git").exists():
        raise RuntimeError(f"'{repo}' is not cloned yet - run the 'repos' step first.")
    fingerprint = {
        "repo": repo,
        "commit": head_commit(repo),
        "embedding_model": embedding_model,
        "document_prefix": prefixes(embedding_model)["document"],
        "file_extensions": sorted(config.FILE_EXTENSIONS),
        "exclude_dirs": sorted(config.EXCLUDE_DIRS),
        "max_file_bytes": config.MAX_FILE_BYTES,
        "embed_text_with_path": config.EMBED_TEXT_WITH_PATH,
        "embed_num_ctx": config.EMBED_NUM_CTX,
    }
    if config.CHUNK_STRATEGY == "function":
        fingerprint["chunk_strategy"] = "function"
        fingerprint["function_max_lines"] = config.FUNCTION_MAX_LINES
    else:
        # Exactly the keys used before function chunking existed, so the
        # sliding-window indexes already in cache/ stay valid.
        fingerprint["chunk_lines"] = config.CHUNK_LINES
        fingerprint["chunk_overlap_lines"] = config.CHUNK_OVERLAP_LINES
    return fingerprint


def _cache_paths(repo: str, embedding_model: str, fingerprint: dict):
    digest = hashlib.sha1(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:10]
    # Plain string concatenation on purpose: Path.with_suffix() would take the
    # ".6b__<digest>" of "qwen3-embedding-0.6b__<digest>" for a file extension
    # and drop it, so every setting would share one cache file.
    stem = f"{repo}__{safe_name(embedding_model)}__{digest}"
    return (
        config.CACHE_DIR / f"{stem}.npy",
        config.CACHE_DIR / f"{stem}.chunks.jsonl",
        config.CACHE_DIR / f"{stem}.json",
    )


def _same_settings(meta_path, fingerprint: dict) -> bool:
    """Double check: the cached index was built with exactly the current settings."""
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return all(meta.get(key) == value for key, value in fingerprint.items())


def _embedding_text(chunk: Chunk, document_prefix: str) -> str:
    body = f"# File: {chunk.path}\n{chunk.text}" if config.EMBED_TEXT_WITH_PATH else chunk.text
    return document_prefix + body


def load_or_build(repo: str, embedding_model: str) -> Index:
    fingerprint = _fingerprint(repo, embedding_model)
    vectors_path, chunks_path, meta_path = _cache_paths(repo, embedding_model, fingerprint)

    if (
        vectors_path.exists()
        and chunks_path.exists()
        and meta_path.exists()
        and _same_settings(meta_path, fingerprint)
    ):
        with open(chunks_path, encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        vectors = np.load(vectors_path)
        if len(chunks) == len(vectors):
            print(f"  {repo} / {embedding_model}: cached index, {len(chunks)} {config.CHUNK_STRATEGY} chunks")
            return Index(repo, embedding_model, chunks, vectors)

    chunks = chunk_repository(repo_path(repo))
    if not chunks:
        raise RuntimeError(f"No files matching FILE_EXTENSIONS found in {repo_path(repo)}.")
    document_prefix = prefixes(embedding_model)["document"]
    texts = [_embedding_text(c, document_prefix) for c in chunks]

    print(f"  {repo} / {embedding_model}: embedding {len(chunks)} {config.CHUNK_STRATEGY} chunks ...")
    started = time.perf_counter()
    vectors = []
    for start in tqdm(range(0, len(texts), config.EMBED_BATCH_SIZE), unit="batch", leave=False):
        batch = texts[start : start + config.EMBED_BATCH_SIZE]
        vectors.extend(ollama_client.embed(embedding_model, batch, config.EMBED_NUM_CTX))
    matrix = _normalize(np.asarray(vectors, dtype=np.float32))
    seconds = time.perf_counter() - started

    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(vectors_path, matrix)
    with open(chunks_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    meta = {
        **fingerprint,
        "n_chunks": len(chunks),
        "n_files": len({c.path for c in chunks}),
        "dimensions": int(matrix.shape[1]),
        "embedding_seconds": round(seconds, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"  {repo} / {embedding_model}: {len(chunks)} {config.CHUNK_STRATEGY} chunks from {meta['n_files']} files, "
        f"{meta['dimensions']} dims, {seconds:.1f} s"
    )
    return Index(repo, embedding_model, chunks, matrix)


def embed_query(embedding_model: str, question: str) -> list[float]:
    text = prefixes(embedding_model)["query"] + question
    return ollama_client.embed(embedding_model, [text], config.EMBED_NUM_CTX)[0]
