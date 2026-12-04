"""RAG answering: retrieve the top-k chunks (sliding windows or functions), ask the LLM."""

import json
import re
import time

from tqdm import tqdm

import config
import ollama_client
from common import append_jsonl, done_ids, load_questions
from indexing import Index, embed_query
from prompts import (
    ANSWER_FORMAT_INSTRUCTION,
    ANSWER_JSON_SCHEMA,
    CODE_INSTRUCTION,
    CODE_SNIPPET_TEMPLATE,
    SYSTEM_PROMPT,
    USER_PROMPT_HEADER,
)


def build_prompt(question: str, hits: list) -> tuple[str, int, bool]:
    """Returns (prompt, chunks used, whether the code budget cut anything)."""
    parts = [USER_PROMPT_HEADER, f"Question: {question}\n\n", CODE_INSTRUCTION]
    budget = config.PROMPT_MAX_CODE_CHARS
    used, truncated = 0, False
    for number, (chunk, _score) in enumerate(hits, start=1):
        code = chunk.text
        if len(code) > budget:
            truncated = True
            if budget < 200:
                break
            code = code[:budget]
        parts.append(f"\nCode {number}:\n")
        parts.append(
            CODE_SNIPPET_TEMPLATE.format(
                path=chunk.path, start_line=chunk.start_line, end_line=chunk.end_line, code=code
            )
        )
        budget -= len(code)
        used += 1
        if truncated:
            break
    parts.append(ANSWER_FORMAT_INSTRUCTION)
    return "".join(parts), used, truncated


def parse_answer(content: str) -> tuple[dict, bool]:
    """The {"thought", "ground_truth", "answer"} JSON; falls back to the raw text."""
    text = content.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if fenced:
        text = fenced.group(1)
    try:
        data = json.loads(text)
        if isinstance(data, dict) and str(data.get("answer", "")).strip():
            return {
                "answer": str(data.get("answer", "")).strip(),
                "thought": str(data.get("thought", "")).strip(),
                "evidence": str(data.get("ground_truth", "")).strip(),
            }, True
    except json.JSONDecodeError:
        pass
    return {"answer": content.strip(), "thought": "", "evidence": ""}, False


def answer_question(question: dict, index: Index, llm_model: str) -> dict:
    started = time.perf_counter()
    query_vector = embed_query(index.embedding_model, question["question"])
    hits = index.search(query_vector, config.TOP_K)
    retrieval_s = time.perf_counter() - started

    prompt, used, truncated = build_prompt(question["question"], hits)
    started = time.perf_counter()
    response = ollama_client.chat(
        llm_model,
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        options={
            "temperature": config.LLM_TEMPERATURE,
            "seed": config.LLM_SEED,
            "num_ctx": config.LLM_NUM_CTX,
            "num_predict": config.LLM_MAX_OUTPUT_TOKENS,
        },
        think=config.LLM_THINK,
        json_schema=ANSWER_JSON_SCHEMA if config.LLM_FORCE_JSON else None,
    )
    generation_s = time.perf_counter() - started

    content = (response.get("message") or {}).get("content") or ""
    parsed, parse_ok = parse_answer(content)
    prompt_tokens = response.get("prompt_eval_count") or 0
    output_tokens = response.get("eval_count") or 0
    return {
        **question,
        **parsed,
        "parse_ok": parse_ok,
        "retrieved": [
            {"path": c.path, "start_line": c.start_line, "end_line": c.end_line, "score": round(s, 4)}
            for c, s in hits
        ],
        "chunks_in_prompt": used,
        "prompt_truncated": truncated,
        "prompt_chars": len(prompt),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "context_overflow": prompt_tokens + output_tokens >= config.LLM_NUM_CTX,
        "done_reason": response.get("done_reason", ""),
        "retrieval_s": round(retrieval_s, 3),
        "generation_s": round(generation_s, 3),
    }


def answer_repo(repo: str, index: Index, llm_model: str, out_path) -> None:
    questions = load_questions(repo)
    finished = done_ids(out_path)
    todo = [q for q in questions if q["qid"] not in finished]
    if not todo:
        print(f"  {repo}: all {len(questions)} questions already answered")
        return
    print(f"  {repo}: answering {len(todo)} of {len(questions)} questions with {llm_model}")
    for question in tqdm(todo, unit="q", leave=False):
        try:
            record = answer_question(question, index, llm_model)
        except ollama_client.OllamaError:
            raise  # Ollama down / model missing: stop instead of failing every question
        except Exception as exc:  # noqa: BLE001 - keep going, record the failure
            record = {**question, "answer": "", "error": f"{type(exc).__name__}: {exc}"}
        if record.get("context_overflow"):
            tqdm.write(
                f"  ! {question['qid']}: prompt + answer reached LLM_NUM_CTX "
                f"({record['prompt_tokens']} + {record['output_tokens']} tokens) - "
                "raise LLM_NUM_CTX or lower PROMPT_MAX_CODE_CHARS"
            )
        append_jsonl(out_path, record)
