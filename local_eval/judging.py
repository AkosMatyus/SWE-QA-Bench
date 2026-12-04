"""LLM-as-a-judge with the paper's protocol: the paper's prompt, 5 dimensions
scored 1-20, each answer judged JUDGE_RUNS times, majority vote per dimension,
overall score = sum of the 5 dimensions (max 100)."""

import json
import os
import re
import statistics
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from tqdm import tqdm

import config
import ollama_client
from common import append_jsonl, done_ids, read_jsonl
from prompts import JUDGE_JSON_SCHEMA, JUDGE_PROMPT_TEMPLATE, SCORE_DIMENSIONS

load_dotenv(config.BASE_DIR / ".env")


# --- Providers -------------------------------------------------------------------

class _Judge:
    name: str

    def complete(self, prompt: str) -> str:
        raise NotImplementedError


class OllamaJudge(_Judge):
    def __init__(self):
        self.name = config.JUDGE_MODEL

    def complete(self, prompt: str) -> str:
        options = {"num_ctx": config.JUDGE_NUM_CTX, "num_predict": config.JUDGE_MAX_OUTPUT_TOKENS}
        if config.JUDGE_TEMPERATURE is not None:
            options["temperature"] = config.JUDGE_TEMPERATURE
        response = ollama_client.chat(
            config.JUDGE_MODEL,
            [{"role": "user", "content": prompt}],
            options=options,
            think=False,
            json_schema=JUDGE_JSON_SCHEMA,
        )
        return (response.get("message") or {}).get("content") or ""


def _api_key() -> str:
    key = os.getenv(config.JUDGE_API_KEY_ENV, "").strip()
    if not key:
        raise RuntimeError(
            f"No API key: set {config.JUDGE_API_KEY_ENV}=... in {config.BASE_DIR / '.env'} "
            "(see .env.example)."
        )
    return key


class AnthropicJudge(_Judge):
    def __init__(self):
        import anthropic  # only needed for this provider

        self.name = config.JUDGE_MODEL
        self.client = anthropic.Anthropic(api_key=_api_key(), max_retries=5)

    def complete(self, prompt: str) -> str:
        kwargs = {
            "model": config.JUDGE_MODEL,
            "max_tokens": config.JUDGE_MAX_OUTPUT_TOKENS,
            "messages": [{"role": "user", "content": prompt}],
        }
        if config.JUDGE_TEMPERATURE is not None:
            kwargs["temperature"] = config.JUDGE_TEMPERATURE
        response = self.client.messages.create(**kwargs)
        return "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        )


class OpenAICompatibleJudge(_Judge):
    def __init__(self):
        from openai import OpenAI  # only needed for this provider

        self.name = config.JUDGE_MODEL
        self.client = OpenAI(api_key=_api_key(), base_url=config.JUDGE_BASE_URL, max_retries=5)

    def complete(self, prompt: str) -> str:
        kwargs = {"model": config.JUDGE_MODEL, "messages": [{"role": "user", "content": prompt}]}
        if config.JUDGE_TEMPERATURE is not None:
            kwargs["temperature"] = config.JUDGE_TEMPERATURE
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""


def make_judge() -> _Judge:
    providers = {"ollama": OllamaJudge, "anthropic": AnthropicJudge, "openai": OpenAICompatibleJudge}
    if config.JUDGE_PROVIDER not in providers:
        raise ValueError(f"JUDGE_PROVIDER must be one of {sorted(providers)}.")
    return providers[config.JUDGE_PROVIDER]()


# --- Scoring -----------------------------------------------------------------------

def parse_scores(text: str) -> dict | None:
    """The 5 integer scores (1-20) from the judge's reply, or None if invalid."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    match = re.search(r"\{.*\}", cleaned, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if "coherence" in data and "reasoning" not in data:  # the paper's PDF names it "coherence"
        data["reasoning"] = data["coherence"]
    scores = {}
    for dim in SCORE_DIMENSIONS:
        try:
            value = int(round(float(data[dim])))
        except (KeyError, TypeError, ValueError):
            return None
        if not 1 <= value <= 20:
            return None
        scores[dim] = value
    return scores


def majority_vote(values: list[int]) -> int:
    """Most frequent score; on a tie, the median rounded down (the stricter choice)."""
    counts = Counter(values).most_common()
    if len(counts) == 1 or counts[0][1] > counts[1][1]:
        return counts[0][0]
    return int(statistics.median_low(values))


def candidate_text(record: dict) -> str:
    answer = (record.get("answer") or "").strip()
    if config.JUDGE_ANSWER_FIELD == "answer+evidence" and record.get("evidence"):
        return f"{answer}\n\nEvidence:\n{record['evidence'].strip()}"
    return answer


def judge_record(judge: _Judge, record: dict) -> dict:
    base = {"qid": record["qid"], "repo": record["repo"], "judge": judge.name}
    candidate = candidate_text(record)
    if not candidate or record.get("error"):
        return {**base, "status": "no_answer", "error": record.get("error", "empty answer")}

    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=record["question"], reference=record["reference"], candidate=candidate
    )
    runs, failures = [], []
    for _ in range(config.JUDGE_RUNS):
        for attempt in range(3):  # retry a reply that doesn't parse
            try:
                reply = judge.complete(prompt)
            except ollama_client.OllamaError:
                raise
            except Exception as exc:  # noqa: BLE001 - API errors are retried, then recorded
                failures.append(f"{type(exc).__name__}: {exc}")
                time.sleep(2 * (attempt + 1))
                continue
            scores = parse_scores(reply)
            if scores:
                runs.append(scores)
                break
            failures.append(f"unparseable reply: {reply[:200]!r}")

    if not runs:
        return {**base, "status": "judge_failed", "error": failures[-1] if failures else "no reply"}

    final = {dim: majority_vote([run[dim] for run in runs]) for dim in SCORE_DIMENSIONS}
    return {
        **base,
        "status": "ok",
        "scores": final,
        "overall": sum(final.values()),
        "valid_runs": len(runs),
        "runs": runs,
        **({"failures": failures} if failures else {}),
    }


def judge_file(judge: _Judge, answers_path, out_path) -> None:
    records = read_jsonl(answers_path)
    finished = done_ids(out_path)
    todo = [r for r in records if r["qid"] not in finished]
    if not todo:
        print(f"  {answers_path.stem}: already judged by {judge.name}")
        return
    print(f"  {answers_path.stem}: judging {len(todo)} answers with {judge.name} x{config.JUDGE_RUNS}")

    lock = threading.Lock()
    workers = max(1, config.JUDGE_MAX_WORKERS)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(judge_record, judge, record) for record in todo]
        for future in tqdm(as_completed(futures), total=len(futures), unit="q", leave=False):
            result = future.result()
            with lock:
                append_jsonl(out_path, result)
