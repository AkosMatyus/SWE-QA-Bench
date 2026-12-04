"""Shared helpers: questions, JSONL files, run names."""

import json
import re
from pathlib import Path

import config


def safe_name(text: str) -> str:
    """Model names like "qwen3.5:4b" -> "qwen3.5-4b" (usable in file names)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")


def chunking_label() -> str:
    """The chunking part of the run name: "w100-o50" (sliding window) or "fn200" (function)."""
    if config.CHUNK_STRATEGY == "function":
        return f"fn{config.FUNCTION_MAX_LINES}"
    return f"w{config.CHUNK_LINES}-o{config.CHUNK_OVERLAP_LINES}"


def run_name(embedding_model: str, llm_model: str) -> str:
    name = (
        f"{safe_name(llm_model)}__{safe_name(embedding_model)}"
        f"__{chunking_label()}-k{config.TOP_K}"
    )
    return f"{name}__{safe_name(config.RUN_TAG)}" if config.RUN_TAG else name


def run_dir(embedding_model: str, llm_model: str) -> Path:
    return config.RESULTS_DIR / run_name(embedding_model, llm_model)


def load_questions(repo: str) -> list[dict]:
    """Questions of one repository, each with a stable id like "flask-007"."""
    path = config.BENCHMARK_DIR / f"{repo}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"No question file for '{repo}': {path}")
    questions = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            number = len(questions) + 1
            questions.append(
                {
                    "qid": f"{repo}-{number:03d}",
                    "repo": repo,
                    "question": record["question"],
                    "reference": record.get("answer", ""),
                }
            )
    if config.MAX_QUESTIONS_PER_REPO:
        questions = questions[: config.MAX_QUESTIONS_PER_REPO]
    return questions


def read_jsonl(path: Path) -> list[dict]:
    """The records of a .jsonl file (one JSON object per line).

    Also reads a file that an editor reformatted (e.g. VS Code "Format
    Document"), where every object spans several indented lines.
    """
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    records, pos = [], 0
    while True:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text):
            return records
        try:
            record, pos = decoder.raw_decode(text, pos)
            if isinstance(record, dict):
                records.append(record)
        except json.JSONDecodeError:
            # A record cut off by an interrupted run: continue with the next
            # record, which starts with "{" at the beginning of a line.
            next_record = text.find("\n{", pos + 1)
            if next_record < 0:
                return records
            pos = next_record + 1


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Start on a new line even if the file doesn't end with one (e.g. after an
    # editor reformatted it or an interrupted run cut the last line).
    starts_mid_line = False
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as f:
            f.seek(-1, 2)
            starts_mid_line = f.read(1) != b"\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(("\n" if starts_mid_line else "") + json.dumps(record, ensure_ascii=False) + "\n")


def done_ids(path: Path) -> set[str]:
    """Question ids already in an output file (so an interrupted run can resume)."""
    return {r["qid"] for r in read_jsonl(path) if "qid" in r}


def settings_snapshot() -> dict:
    """All UPPERCASE settings of config.py, JSON-serializable."""
    snapshot = {}
    for key in dir(config):
        if key.isupper():
            value = getattr(config, key)
            snapshot[key] = str(value) if isinstance(value, Path) else value
    return snapshot
