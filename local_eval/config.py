"""
Every setting of the local SWE-QA evaluation lives in this file.

Pipeline (paper: "SWE-QA: Can Language Models Answer Repository-level Code
Questions?", Sliding Window RAG baseline), with the models running locally
in Ollama:

    repos   -> clone the benchmark repositories at their pinned commits
    index   -> split source files into overlapping line windows and embed them
    answer  -> retrieve the top-k windows for each question and let the LLM answer
    judge   -> score each answer against the reference answer (LLM-as-a-judge,
               5 dimensions x 1-20 points = 100, majority vote over several runs)
    report  -> write the results to CSV files

Edit the values below, then run (from this folder):  python run.py
API keys are NOT stored here: put them into local_eval/.env (see .env.example).
"""

from pathlib import Path

# =============================================================================
# Paths
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent        # .../SWE-QA-Bench/local_eval
REPO_ROOT = BASE_DIR.parent                        # .../SWE-QA-Bench

# Question files: <repo>.jsonl with "question" and "answer" (reference) fields.
# Point this to another folder to evaluate e.g. translated questions.
BENCHMARK_DIR = REPO_ROOT / "Benchmark"
# "<git url> <commit>" per line - the code state each question was written for.
REPO_COMMIT_FILE = REPO_ROOT / "repo_commit.txt"

REPOS_DIR = BASE_DIR / "data" / "repos"            # cloned benchmark repositories
CACHE_DIR = BASE_DIR / "cache"                     # embedding indexes, reused between runs
RESULTS_DIR = BASE_DIR / "results"                 # answers, judgments and CSV files

# =============================================================================
# What to run
# =============================================================================
# Steps run by run.py, in this order. Examples:
#   ["judge", "report"]  -> re-score existing answers (e.g. with another judge)
#   ["report"]           -> only rebuild the CSV files
STEPS = ["repos", "index", "answer", "judge", "report"]

# Benchmark repositories (file names in BENCHMARK_DIR without ".jsonl").
# flask and requests are the two smallest ones (83 and 36 files).
REPOS = ["requests", "flask", "astropy", "conan", "django", "matplotlib", "pylint", "pytest", "reflex", "scikit-learn", "sphinx", "sqlfluff", "streamlink", "sympy", "xarray"]

# Questions per repository: None = all, a small number (e.g. 3) = quick test run.
MAX_QUESTIONS_PER_REPO = None

# Optional label added to the run folder name, e.g. "hu" or "test".
RUN_TAG = "t07-out8192"

# =============================================================================
# Models under test (each embedding x LLM combination is a separate run)
# =============================================================================
EMBEDDING_MODELS = ["qwen3-embedding:0.6b"]
LLM_MODELS = ["qwen3.5:4b"]

# =============================================================================
# Ollama
# =============================================================================
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_TIMEOUT_SECONDS = 900          # one request; long prompts on a small GPU can be slow
OLLAMA_KEEP_ALIVE = "30m"             # keep models loaded between requests

# =============================================================================
# Chunking - how the code is cut into the pieces that get embedded
# =============================================================================
# "sliding_window": windows of CHUNK_LINES lines overlapping by
#                   CHUNK_OVERLAP_LINES lines (the paper's Sliding Window RAG)
# "function":       one chunk per function / method, from Python's syntax tree;
#                   the code between functions (imports, class headers, ...)
#                   becomes chunks of its own. The same chunking as the
#                   "Function" switch of the RAG app (rag-based-ai-assistant).
# The strategy is part of the run name (w100-o50 / fn200), so both can be
# compared side by side in summary.csv.
CHUNK_STRATEGY = "function"

# Sliding window (paper: 500-line windows, 100-line overlap)
CHUNK_LINES = 100
CHUNK_OVERLAP_LINES = 50

# Function: a function (or block of other code) longer than this many lines
# is cut into pieces of this size. Same default as the RAG app.
FUNCTION_MAX_LINES = 200

# Files that are indexed. The paper's sliding-window code isn't in the
# released repository; source files are the documented intent ("code snippets").
FILE_EXTENSIONS = [".py"]
EXCLUDE_DIRS = [".git", "__pycache__", ".tox", ".venv", "venv", "node_modules", "build", "dist"]
MAX_FILE_BYTES = 1_000_000            # larger files are skipped

# Put "# File: <path>" above each window before embedding it (not in the paper).
EMBED_TEXT_WITH_PATH = False

# =============================================================================
# Embedding
# =============================================================================
EMBED_BATCH_SIZE = 16                 # windows per Ollama /api/embed request
# Context window of the embedding model in tokens. A 500-line window can be
# several thousand tokens; anything longer is truncated by Ollama.
EMBED_NUM_CTX = 8192

# Text put in front of queries / documents before embedding, per model family
# (the part of the model name before ":"). Instruction-tuned embedding models
# expect a task instruction on the query only. Unlisted models get none.
# (The paper's voyage-code-3 used input_type="query" / "document" instead.)
EMBED_PREFIXES = {
    "qwen3-embedding": {
        "query": (
            "Instruct: Given a question about a software repository, "
            "retrieve the source code that answers it\nQuery:"
        ),
        "document": "",
    },
    "nomic-embed-text": {"query": "search_query: ", "document": "search_document: "},
    "embeddinggemma": {"query": "task: code retrieval | query: ", "document": "title: none | text: "},
}

# =============================================================================
# Retrieval
# =============================================================================
TOP_K = 10                            # paper: 10 windows per question

# =============================================================================
# Answer generation (LLM under test)
# =============================================================================
LLM_TEMPERATURE = 0.7                 # paper: 0 for every model
LLM_SEED = 42
LLM_THINK = False                     # thinking mode of Qwen3 / Qwen3.5 models
LLM_NUM_CTX = 32768                   # context window (prompt + answer) in tokens
LLM_MAX_OUTPUT_TOKENS = 8192
# Upper limit for the retrieved code put into one prompt, in characters
# (~3.5 characters per token). Windows are added best-first; the one that
# crosses the limit is cut and the rest are left out. Keep it below
# LLM_NUM_CTX * 3.5 minus room for the instructions and the answer.
PROMPT_MAX_CODE_CHARS = 90_000
# Ask Ollama to force the {"thought", "ground_truth", "answer"} JSON format
# the paper's prompt requests (small models often break it otherwise).
LLM_FORCE_JSON = True

# =============================================================================
# Judge (LLM-as-a-judge, paper's prompt: correctness, completeness,
# relevance, clarity, reasoning; 1-20 each, overall = sum, max 100)
# =============================================================================
# "anthropic" - Claude API (native SDK)
# "openai"    - any OpenAI-compatible API (OpenAI, OpenRouter, ...)
# "ollama"    - a local model
JUDGE_PROVIDER = "ollama"
JUDGE_MODEL = "gemma4:12b"
JUDGE_BASE_URL = None                 # "openai" only, e.g. "https://openrouter.ai/api/v1"; None = api.openai.com
JUDGE_API_KEY_ENV = "ANTHROPIC_API_KEY"   # name of the variable in local_eval/.env holding the key

# Paper: every answer is judged 5 times, majority vote per dimension.
JUDGE_RUNS = 5
# None = the provider's default. Claude 4.7 and newer models (e.g. Sonnet 5.5)
# reject a temperature setting, so leave None for them. With a local judge at
# temperature 0 every run gives the same scores - then use JUDGE_RUNS = 1.
JUDGE_TEMPERATURE = None
JUDGE_MAX_OUTPUT_TOKENS = 400
JUDGE_NUM_CTX = 16384                 # "ollama" judge only
JUDGE_MAX_WORKERS = 1                 # parallel judge requests: 1 for a local judge, 4-8 for a cloud API

# What the judge sees from the generated JSON:
#   "answer"           - only the final answer field (as in the paper's scripts)
#   "answer+evidence"  - the answer followed by the "ground_truth" evidence field
JUDGE_ANSWER_FIELD = "answer"

# Presets - copy the lines you need over the values above:
#   Claude Sonnet 5.5 (recommended):
#       JUDGE_PROVIDER = "anthropic"; JUDGE_MODEL = "claude-sonnet-5-5"; JUDGE_API_KEY_ENV = "ANTHROPIC_API_KEY"
#       JUDGE_MAX_WORKERS = 4
#   The paper's judge, Claude Sonnet 4.5 (retired on the Claude API on 2026-11-30):
#       JUDGE_PROVIDER = "anthropic"; JUDGE_MODEL = "claude-sonnet-4-5-20250929"; JUDGE_TEMPERATURE = 0
#   Through OpenRouter:
#       JUDGE_PROVIDER = "openai"; JUDGE_BASE_URL = "https://openrouter.ai/api/v1"; JUDGE_API_KEY_ENV = "OPENROUTER_API_KEY"
#   Local (free, weaker - good for test runs):
#       JUDGE_PROVIDER = "ollama"; JUDGE_MODEL = "gemma4:12b"; JUDGE_MAX_WORKERS = 1

# =============================================================================
# CSV output
# =============================================================================
# ";" with decimal comma opens correctly in Excel with Hungarian regional
# settings; use "," and False for English settings / pandas defaults.
CSV_DELIMITER = ";"
CSV_DECIMAL_COMMA = True
# Put the question, the generated answer and the reference answer into
# per_question.csv as well (handy for manual checking, makes the file wide).
CSV_INCLUDE_TEXTS = True
