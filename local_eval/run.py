"""Runs the steps listed in config.STEPS.

    python run.py                    # everything in config.STEPS
    python run.py --steps judge report
"""

import argparse
import json
import sys
import time
from datetime import datetime

import config
import ollama_client
from common import run_dir, safe_name, settings_snapshot

VALID_STEPS = ["repos", "index", "answer", "judge", "report"]


def step_repos() -> dict:
    from repos import prepare_repo

    return {repo: prepare_repo(repo) for repo in config.REPOS}


def step_index() -> None:
    from indexing import load_or_build

    ollama_client.require_models(config.EMBEDDING_MODELS)
    for embedding_model in config.EMBEDDING_MODELS:
        for repo in config.REPOS:
            load_or_build(repo, embedding_model)


def _write_run_config(path, embedding_model: str, llm_model: str, digests: dict) -> None:
    from repos import head_commit

    settings = settings_snapshot()
    meta = {
        "embedding_model": embedding_model,
        "llm_model": llm_model,
        "model_digests": {m: digests.get(m, "") for m in (embedding_model, llm_model)},
        "repo_commits": {repo: head_commit(repo) for repo in config.REPOS},
        "settings": settings,
        "updated": datetime.now().isoformat(timespec="seconds"),
    }
    config_file = path / "run_config.json"
    if config_file.exists():
        previous = json.loads(config_file.read_text(encoding="utf-8"))
        changed = [
            key for key in ("LLM_TEMPERATURE", "LLM_SEED", "LLM_THINK", "LLM_NUM_CTX",
                            "LLM_MAX_OUTPUT_TOKENS", "PROMPT_MAX_CODE_CHARS", "LLM_FORCE_JSON",
                            "BENCHMARK_DIR", "FILE_EXTENSIONS", "EMBED_PREFIXES")
            if previous.get("settings", {}).get(key) != settings.get(key)
        ]
        has_answers = any(p.stat().st_size > 0 for p in (path / "answers").glob("*.jsonl"))
        if changed and has_answers:
            # Mixing answers made with different settings in one run would make
            # its averages meaningless, so stop instead of silently continuing.
            raise RuntimeError(
                f"{path.name}: these settings changed since the answers in this folder were made: "
                f"{', '.join(changed)}.\nSet RUN_TAG in config.py to start a separate run "
                "(or delete the folder to redo this one)."
            )
    path.mkdir(parents=True, exist_ok=True)
    config_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def step_answer() -> None:
    from answering import answer_repo
    from indexing import load_or_build

    digests = ollama_client.require_models(config.EMBEDDING_MODELS + config.LLM_MODELS)
    for embedding_model in config.EMBEDDING_MODELS:
        indexes = {repo: load_or_build(repo, embedding_model) for repo in config.REPOS}
        for llm_model in config.LLM_MODELS:
            path = run_dir(embedding_model, llm_model)
            print(f"\n  run: {path.name}")
            _write_run_config(path, embedding_model, llm_model, digests)
            for repo in config.REPOS:
                answer_repo(repo, indexes[repo], llm_model, path / "answers" / f"{repo}.jsonl")


def step_judge() -> None:
    from judging import judge_file, make_judge

    if config.JUDGE_PROVIDER == "ollama":
        ollama_client.require_models([config.JUDGE_MODEL])
    judge = make_judge()
    for embedding_model in config.EMBEDDING_MODELS:
        for llm_model in config.LLM_MODELS:
            path = run_dir(embedding_model, llm_model)
            print(f"\n  run: {path.name}")
            for repo in config.REPOS:
                answers = path / "answers" / f"{repo}.jsonl"
                if not answers.exists():
                    print(f"  {repo}: no answers yet (run the 'answer' step first)")
                    continue
                out = path / "judgments" / f"{repo}__{safe_name(judge.name)}.jsonl"
                judge_file(judge, answers, out)


def step_report() -> None:
    from report import write_reports

    write_reports()


def main() -> int:
    parser = argparse.ArgumentParser(description="Local SWE-QA RAG evaluation (sliding window / function chunking)")
    parser.add_argument("--steps", nargs="+", choices=VALID_STEPS, help="override config.STEPS")
    steps = parser.parse_args().steps or config.STEPS

    unknown = [s for s in steps if s not in VALID_STEPS]
    if unknown:
        print(f"Unknown step(s) in config.STEPS: {unknown}. Valid: {VALID_STEPS}")
        return 2

    actions = {
        "repos": step_repos,
        "index": step_index,
        "answer": step_answer,
        "judge": step_judge,
        "report": step_report,
    }
    for step in VALID_STEPS:  # always in pipeline order
        if step not in steps:
            continue
        print(f"\n=== {step} ===")
        started = time.perf_counter()
        try:
            actions[step]()
        except (ollama_client.OllamaError, RuntimeError, FileNotFoundError, ValueError) as exc:
            print(f"\nStopped in step '{step}':\n{exc}")
            return 1
        print(f"  ({time.perf_counter() - started:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
