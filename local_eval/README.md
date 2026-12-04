# Local SWE-QA evaluation (Sliding Window / Function chunking RAG + LLM-as-a-judge)

Re-runs the **Sliding Window RAG** baseline of the SWE-QA paper with **local
models in Ollama** instead of voyage-code-3 and cloud LLMs - or the same
pipeline with **function chunking** (`CHUNK_STRATEGY`) - and scores the
answers with the paper's LLM-as-a-judge protocol. Every setting is in
[`config.py`](config.py); results end up in CSV files.

```
repos  -> clone the benchmark repositories at their pinned commits (repo_commit.txt)
index  -> cut the code into chunks (sliding windows or functions), embed them
answer -> top-10 chunks per question -> the LLM answers in the paper's JSON format
judge  -> correctness, completeness, relevance, clarity, reasoning (1-20 each),
          overall = sum (max 100); judged 5x, majority vote per dimension
report -> results/<run>/per_question.csv and results/summary.csv
```

## Same as the paper / different

| | Paper | Here |
|---|---|---|
| Chunking | sliding window, 500 lines, 100 overlap | same (`CHUNK_LINES`, `CHUNK_OVERLAP_LINES`), or function chunking (`CHUNK_STRATEGY = "function"`, see below) |
| Retrieval | top-10, FAISS | top-10, exact cosine search (same result as a flat FAISS index) |
| Embedding model | voyage-code-3 (API) | Ollama, e.g. `qwen3-embedding:0.6b` |
| Answering LLM | GPT-5.1, Gemini, Qwen3-Coder, ... | Ollama, e.g. `qwen3.5:4b`; temperature 0 as in the paper |
| Answer prompt | `code_formatting.py` + `sliding_windows_rag.py` | copied word for word (see `prompts.py`); snippets rendered with the original's readable template instead of a Python object dump |
| Judge prompt | Prompt 3 / `llm-as-a-judge.py` | copied word for word |
| Judge model | Claude Sonnet 4.5, 5 runs, majority vote | configurable; 5 runs + majority vote (tie: lower median) |
| Indexed files | not in the released code | `.py` files (`FILE_EXTENSIONS`) |
| Prompt size | not limited | retrieved code capped at `PROMPT_MAX_CODE_CHARS` to fit the local context window; `chunks_in_prompt` in the CSV shows how many of the 10 windows fit |

Extra column, not a paper metric: `ref_file_recall` - the share of files named
in the reference answer that appear among the retrieved chunks. It measures
the embedding model's retrieval on its own, independently of the LLM.

## Chunking strategies

`CHUNK_STRATEGY` in `config.py` chooses how the code is cut into chunks:

- **`"sliding_window"`** - windows of `CHUNK_LINES` lines overlapping by
  `CHUNK_OVERLAP_LINES` lines, regardless of the code's structure (the paper's
  Sliding Window RAG).
- **`"function"`** - one chunk per function and per method, with exact
  boundaries from Python's syntax tree (`ast`). Decorators and the comment
  lines right above a function belong to it; a nested function stays inside
  the enclosing one. The code between functions (imports, class headers with
  docstrings and attributes, module-level code) becomes chunks of its own, so
  no line is lost. Anything longer than `FUNCTION_MAX_LINES` is cut into pieces
  of that size. This is exactly the "Function" chunking of the RAG app
  (`rag-based-ai-assistant`); the only difference is the handful of files that
  don't parse (14 of about 12,000 in the benchmark repositories, all
  deliberately broken test fixtures), which are cut into `FUNCTION_MAX_LINES`-line
  pieces here.

The strategy is part of the run folder name (`w100-o50` vs `fn200`) and has its
own `chunking` column in the CSV files, so the two can be compared side by side
in `summary.csv`. Each strategy has its own embedding cache, so switching back
and forth doesn't re-embed anything.

Function chunks are much smaller (typically 10-15 lines, versus 100-line
windows), so the same `TOP_K = 10` gives the LLM far less code. That is part of
what the comparison measures; for a comparison at a similar amount of code,
run function chunking with a larger `TOP_K` as well (it is in the run name).

## Setup (Windows, from the `SWE-QA-Bench` folder)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r local_eval\requirements.txt

ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:4b
ollama pull gemma4:12b          # only for the local judge
```

For a Claude judge, copy `local_eval/.env.example` to `local_eval/.env` and
put the API key in it (the file is git-ignored). Git must be installed for
the `repos` step.

## Running

```powershell
cd local_eval
python run.py                       # the steps in config.STEPS
python run.py --steps judge report  # e.g. re-score existing answers
```

**Quick test first:** set `MAX_QUESTIONS_PER_REPO = 3` and `JUDGE_RUNS = 1`
in `config.py`, run, look at the CSV files, then set them back (`None`, `5`)
and use a new `RUN_TAG` (or delete the test folder in `results/`).

Interrupted runs continue where they stopped: questions that already have an
answer or a score are skipped. Embedding indexes are cached in `cache/` and
reused as long as the repository, the embedding model and the chunking
settings (strategy included) are the same.

## Results

```
results/
  summary.csv                                   averages: one row per run x judge x repo (+ ALL)
  errors.csv                                    every problem of every run, one row each
  qwen3.5-4b__qwen3-embedding-0.6b__w100-o50-k10/
    run_config.json                             every setting, model digests, repo commits
    answers/<repo>.jsonl                        answers, retrieved chunks, tokens, timings
    judgments/<repo>__<judge>.jsonl             each judge run's scores + the majority vote
    per_question.csv                            one row per question (and judge)
```

The run folder name is `<llm>__<embedding>__w<window>-o<overlap>-k<top-k>[__<RUN_TAG>]`
for sliding windows and `<llm>__<embedding>__fn<max lines>-k<top-k>[__<RUN_TAG>]`
for function chunking.
If a setting that changes the answers (temperature, context size, ...) is
edited while a run folder already has answers, `run.py` stops instead of
mixing them; set a new `RUN_TAG` for the new configuration.

CSV files use `;` and decimal commas so they open correctly in Excel with
Hungarian regional settings (`CSV_DELIMITER`, `CSV_DECIMAL_COMMA`).

Main columns of `per_question.csv`: `status` (`ok`, `not_judged`,
`no_answer`, `judge_failed`), the five scores, `overall`, `judge_valid_runs`,
`answer_words`, `parse_ok` (the LLM returned valid JSON), `chunks_in_prompt`,
`prompt_truncated`, `prompt_tokens`, `generation_s`, `ref_file_recall`, and
the question, answer and reference texts (`CSV_INCLUDE_TEXTS`).

`errors.csv` lists the problems found in every run, so they can be checked
after a measurement (filter the `run` column in Excel):

| `type` | Meaning |
|---|---|
| `json_parse_failure` | the LLM's reply wasn't the requested JSON (usually cut off at `LLM_MAX_OUTPUT_TOKENS`); the raw text was judged |
| `answer_error` | answering the question crashed, there is no answer |
| `context_overflow` | prompt + reply filled the whole context window (`LLM_NUM_CTX`) |
| `judge_failed` | no judge run returned valid scores, the question has no score |
| `judge_retries` | some judge attempts failed, the score comes from the valid runs |

Each row has a short `detail`, the `overall` score the answer got, the token
counts, `output_end` (the last ~400 characters of the reply on one line - where
and how it stopped) and, with `CSV_INCLUDE_TEXTS`, the full `raw_output`.

The `.jsonl` files can be opened in an editor; they are still read correctly
if the editor reformats them.

## Typical experiments

- **Compare sliding window and function chunking:** run once with each
  `CHUNK_STRATEGY`, keeping every other setting (and `RUN_TAG`) the same.
- **Compare LLMs or embedding models:** list several in `LLM_MODELS` /
  `EMBEDDING_MODELS`; every combination becomes a run, and `summary.csv`
  puts them side by side. For a new embedding model, check `EMBED_PREFIXES`.
- **Another judge on the same answers:** change the `JUDGE_*` settings and
  run `--steps judge report`. Each judge gets its own rows.
- **Translated (e.g. Hungarian) questions:** put the translated
  `<repo>.jsonl` files in a folder, point `BENCHMARK_DIR` to it and set
  `RUN_TAG = "hu"`.

## Notes

- 500-line windows are long: ten of them are about 65-85k characters on
  flask/requests, up to ~190k. With `LLM_NUM_CTX = 32768` the code budget is
  90k characters, so occasionally fewer than 10 windows fit. A larger
  context needs more VRAM; check `ollama ps` that the model still runs at
  `100% GPU`.
- A local judge at temperature 0 gives the same scores every run - set
  `JUDGE_RUNS = 1` then. A cloud judge (Claude) varies slightly between
  runs, which is what the majority vote is for.
- Claude 4.7 and newer models (e.g. Sonnet 5.5) reject a temperature
  setting: keep `JUDGE_TEMPERATURE = None` for them.
