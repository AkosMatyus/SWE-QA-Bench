"""CSV reports.

results/<run>/per_question.csv  one row per question (and judge) of that run
results/summary.csv             averages per run, judge and repository (+ "ALL"),
                                every run in results/ side by side
results/errors.csv              every problem of every run, one row each:
                                broken/cut-off answers, answering and judging errors
"""

import csv
import json
import re
import statistics
from collections import Counter
from pathlib import Path

import config
from common import read_jsonl
from prompts import SCORE_DIMENSIONS


def _fmt(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, float):
        text = f"{value:.2f}"
        return text.replace(".", ",") if config.CSV_DECIMAL_COMMA else text
    return value


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # utf-8-sig: Excel only shows accented characters correctly with a BOM
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, delimiter=config.CSV_DELIMITER, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: _fmt(row.get(key)) for key in columns})
    except PermissionError:
        # Windows locks a file while Excel has it open
        print(f"  ! can't write {path} - is it open in Excel? Close it and run: python run.py --steps report")
        return False
    return True


def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


# --- Extra retrieval diagnostic (not a paper metric) -------------------------------
# Most SWE-QA reference answers name the files they rely on. Checking which of
# those files appear among the retrieved windows shows how well the embedding
# model found the right code, independently of the LLM.

def _path_pattern():
    extensions = "|".join(re.escape(e.lstrip(".")) for e in config.FILE_EXTENSIONS)
    return re.compile(rf"[A-Za-z0-9_./\\-]+\.(?:{extensions})\b")


def reference_files(reference: str) -> list[str]:
    found = []
    for match in _path_pattern().findall(reference or ""):
        path = match.replace("\\", "/").lstrip("./")
        if path and path not in found:
            found.append(path)
    # "sessions.py" and "src/requests/sessions.py" in one answer are the same file
    return [p for p in found if not any(o != p and o.endswith("/" + p) for o in found)]


def _same_file(retrieved: str, mentioned: str) -> bool:
    return (
        retrieved == mentioned
        or retrieved.endswith("/" + mentioned)
        or mentioned.endswith("/" + retrieved)
    )


def file_recall(reference: str, retrieved_paths: list[str]):
    mentioned = reference_files(reference)
    if not mentioned:
        return None
    hits = sum(any(_same_file(r, m) for r in retrieved_paths) for m in mentioned)
    return hits / len(mentioned)


# --- Reading a run -------------------------------------------------------------------

def _load_run(run_dir: Path) -> tuple[dict, dict, dict]:
    """(run_config.json, qid -> answer record, judge -> qid -> judgment record)"""
    meta = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    answers = {}
    for path in sorted((run_dir / "answers").glob("*.jsonl")):
        for record in read_jsonl(path):
            answers[record["qid"]] = record

    judgments: dict[str, dict[str, dict]] = {}
    for path in sorted((run_dir / "judgments").glob("*.jsonl")):
        for record in read_jsonl(path):
            judgments.setdefault(record["judge"], {})[record["qid"]] = record
    return meta, answers, judgments


# --- Per-run rows --------------------------------------------------------------------

def _chunking_of(meta: dict) -> str:
    """"function (max 200 lines)" / "sliding window 100/50", from the run's
    settings (runs made before function chunking existed are sliding window)."""
    settings = meta.get("settings", {})
    if settings.get("CHUNK_STRATEGY") == "function":
        return f"function (max {settings.get('FUNCTION_MAX_LINES')} lines)"
    return f"sliding window {settings.get('CHUNK_LINES')}/{settings.get('CHUNK_OVERLAP_LINES')}"


def _run_rows(run_dir: Path, meta: dict, answers: dict, judgments: dict) -> list[dict]:
    judges = sorted(judgments) or [""]
    chunking = _chunking_of(meta)
    rows = []
    for judge in judges:
        for qid, answer in answers.items():
            retrieved_files = list(dict.fromkeys(r["path"] for r in answer.get("retrieved", [])))
            row = {
                "run": run_dir.name,
                "embedding_model": meta["embedding_model"],
                "llm_model": meta["llm_model"],
                "chunking": chunking,
                "judge": judge,
                "repo": answer["repo"],
                "qid": qid,
                "answer_error": bool(answer.get("error")),
                "answer_words": len((answer.get("answer") or "").split()),
                "parse_ok": answer.get("parse_ok"),
                "chunks_in_prompt": answer.get("chunks_in_prompt"),
                "prompt_truncated": answer.get("prompt_truncated"),
                "prompt_tokens": answer.get("prompt_tokens"),
                "output_tokens": answer.get("output_tokens"),
                "retrieval_s": answer.get("retrieval_s"),
                "generation_s": answer.get("generation_s"),
                "ref_files": " | ".join(reference_files(answer.get("reference", ""))),
                "retrieved_files": " | ".join(retrieved_files),
                "ref_file_recall": file_recall(answer.get("reference", ""), retrieved_files),
                "question": answer.get("question"),
                "answer": answer.get("answer") or answer.get("error", ""),
                "reference": answer.get("reference"),
            }
            judgment = judgments.get(judge, {}).get(qid)
            if judgment is None:
                row["status"] = "error" if answer.get("error") else "not_judged"
            else:
                row["status"] = judgment["status"]
                if judgment["status"] == "ok":
                    row.update(judgment["scores"])
                    row["overall"] = judgment["overall"]
                    row["judge_valid_runs"] = judgment["valid_runs"]
            rows.append(row)
    return rows


PER_QUESTION_COLUMNS = [
    "run", "embedding_model", "llm_model", "chunking", "judge", "repo", "qid", "status",
    *SCORE_DIMENSIONS, "overall", "judge_valid_runs",
    "answer_words", "parse_ok", "chunks_in_prompt", "prompt_truncated",
    "prompt_tokens", "output_tokens", "retrieval_s", "generation_s",
    "ref_file_recall", "ref_files", "retrieved_files",
]
TEXT_COLUMNS = ["question", "answer", "reference"]

SUMMARY_COLUMNS = [
    "run", "embedding_model", "llm_model", "chunking", "judge", "repo", "questions", "scored",
    *SCORE_DIMENSIONS, "overall", "overall_std",
    "answer_words", "generation_s", "ref_file_recall", "chunks_in_prompt",
    "json_parse_failures", "prompts_truncated", "answer_errors",
]


def _summary(rows: list[dict], repo: str) -> dict:
    scored = [r for r in rows if r.get("status") == "ok"]
    overall = [r["overall"] for r in scored]
    summary = {
        "run": rows[0]["run"],
        "embedding_model": rows[0]["embedding_model"],
        "llm_model": rows[0]["llm_model"],
        "chunking": rows[0]["chunking"],
        "judge": rows[0]["judge"],
        "repo": repo,
        "questions": len(rows),
        "scored": len(scored),
        "overall": _mean(overall),
        "overall_std": statistics.stdev(overall) if len(overall) > 1 else None,
        "answer_words": _mean([r["answer_words"] for r in rows]),
        "generation_s": _mean([r["generation_s"] for r in rows]),
        "ref_file_recall": _mean([r["ref_file_recall"] for r in rows]),
        "chunks_in_prompt": _mean([r["chunks_in_prompt"] for r in rows]),
        "json_parse_failures": sum(1 for r in rows if r.get("parse_ok") is False),
        "prompts_truncated": sum(1 for r in rows if r.get("prompt_truncated")),
        "answer_errors": sum(1 for r in rows if r.get("answer_error")),
    }
    for dim in SCORE_DIMENSIONS:
        summary[dim] = _mean([r[dim] for r in scored])
    return summary


# --- Error list ----------------------------------------------------------------------
# One row per problem, so they can be looked at after a run:
#   json_parse_failure  the LLM's reply wasn't the requested JSON; the raw text
#                       was judged instead (usually cut off at the output limit)
#   answer_error        answering this question crashed (no answer at all)
#   context_overflow    prompt + reply filled the whole context window (LLM_NUM_CTX)
#   judge_failed        no judge run returned valid scores - the question has no score
#   judge_retries       some judge attempts failed; the score is from the valid runs

ERROR_COLUMNS = [
    "run", "repo", "qid", "judge", "type", "detail", "overall",
    "done_reason", "prompt_tokens", "output_tokens", "output_end", "question",
]
ERROR_TEXT_COLUMNS = ["raw_output"]


def _one_line_tail(text: str, length: int = 400) -> str:
    """The end of a reply on one line - enough to see where and how it stopped."""
    flat = " ".join((text or "").split())
    return flat if len(flat) <= length else "..." + flat[-length:]


def _answer_problems(answer: dict) -> list[tuple[str, str]]:
    problems = []
    if answer.get("error"):
        problems.append(("answer_error", answer["error"]))
    elif answer.get("parse_ok") is False:
        if not (answer.get("answer") or "").strip():
            detail = "the model returned an empty reply"
        elif answer.get("done_reason") == "length" and not answer.get("context_overflow"):
            detail = (
                f"cut off at the output limit ({answer.get('output_tokens')} tokens, "
                "LLM_MAX_OUTPUT_TOKENS) - the raw text was judged"
            )
        else:
            detail = f"not valid JSON (done_reason: {answer.get('done_reason') or '?'}) - the raw text was judged"
        problems.append(("json_parse_failure", detail))
    if answer.get("context_overflow"):
        problems.append((
            "context_overflow",
            f"prompt + reply filled LLM_NUM_CTX ({answer.get('prompt_tokens')} + "
            f"{answer.get('output_tokens')} tokens)",
        ))
    return problems


def _judge_problem(judgment: dict) -> tuple[str, str] | None:
    if judgment["status"] == "judge_failed":
        return "judge_failed", judgment.get("error", "")
    failures = judgment.get("failures") or []
    if judgment["status"] == "ok" and failures:
        return (
            "judge_retries",
            f"{len(failures)} failed judge attempt(s), score from {judgment['valid_runs']} "
            f"valid run(s); last error: {failures[-1][:300]}",
        )
    return None


def _error_rows(run_dir: Path, answers: dict, judgments: dict) -> list[dict]:
    judges = sorted(judgments) or [""]
    rows = []
    for qid, answer in answers.items():
        base = {
            "run": run_dir.name,
            "repo": answer["repo"],
            "qid": qid,
            "done_reason": answer.get("done_reason"),
            "prompt_tokens": answer.get("prompt_tokens"),
            "output_tokens": answer.get("output_tokens"),
            "output_end": _one_line_tail(answer.get("answer") or ""),
            "question": answer.get("question"),
            "raw_output": answer.get("answer") or "",
        }
        answer_problems = _answer_problems(answer)
        for judge in judges:
            judgment = judgments.get(judge, {}).get(qid)
            overall = judgment.get("overall") if judgment else None
            problems = list(answer_problems)
            if judgment:
                judge_problem = _judge_problem(judgment)
                if judge_problem:
                    problems.append(judge_problem)
            for kind, detail in problems:
                rows.append({**base, "judge": judge, "type": kind, "detail": detail, "overall": overall})
    return rows


# --- Writing -------------------------------------------------------------------------

def write_reports() -> None:
    run_dirs = sorted(p for p in config.RESULTS_DIR.glob("*") if (p / "run_config.json").exists())
    if not run_dirs:
        print("  no runs in results/ yet")
        return
    columns = PER_QUESTION_COLUMNS + (TEXT_COLUMNS if config.CSV_INCLUDE_TEXTS else [])
    summary_rows, error_rows = [], []
    for run_dir in run_dirs:
        meta, answers, judgments = _load_run(run_dir)
        rows = _run_rows(run_dir, meta, answers, judgments)
        if not rows:
            continue
        if _write_csv(run_dir / "per_question.csv", rows, columns):
            print(f"  {run_dir / 'per_question.csv'}")
        for judge in sorted({r["judge"] for r in rows}):
            judge_rows = [r for r in rows if r["judge"] == judge]
            for repo in sorted({r["repo"] for r in judge_rows}):
                summary_rows.append(_summary([r for r in judge_rows if r["repo"] == repo], repo))
            summary_rows.append(_summary(judge_rows, "ALL"))
        error_rows.extend(_error_rows(run_dir, answers, judgments))

    if _write_csv(config.RESULTS_DIR / "summary.csv", summary_rows, SUMMARY_COLUMNS):
        print(f"  {config.RESULTS_DIR / 'summary.csv'}")

    error_columns = ERROR_COLUMNS + (ERROR_TEXT_COLUMNS if config.CSV_INCLUDE_TEXTS else [])
    if _write_csv(config.RESULTS_DIR / "errors.csv", error_rows, error_columns):
        counts = Counter(r["type"] for r in error_rows)
        listed = ", ".join(f"{kind}: {n}" for kind, n in counts.most_common()) or "no problems"
        print(f"  {config.RESULTS_DIR / 'errors.csv'} ({listed})")
