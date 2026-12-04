"""
Prompts, copied from the original SWE-QA-Bench code so the evaluation stays
comparable with the paper:

- answer generation: Experiment/Script/rag_sliding_window/sliding_windows_rag.py
  and Experiment/Script/code_formatting.py
- judging: Benchmark construction/score/llm-as-a-judge.py (Prompt 3 in the paper)

One deliberate difference: the original's active format_code_from_list() puts
str(CodeNode) (a Python object dump with escaped newlines) into the prompt.
Here each window is rendered with the readable template the original file also
defines (CODE_FORMATITING_PROMPT), reduced to the fields a sliding window has.
"""

# --- Answer generation -------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a professional code analysis assistant, you are good at explaining "
    "code and answering programming questions."
)

USER_PROMPT_HEADER = (
    "You are a professional code analysis assistant. Please answer the question "
    "based on the following code snippets.\n\n"
)

CODE_INSTRUCTION = """
These are the code snippets that are potentially related to the question, please answer your question based on the following retrieved code information.
"""

CODE_SNIPPET_TEMPLATE = """
## Code Information
- File Name: {path}
- Lines: {start_line}-{end_line}
- Code Snippet: 
```
{code}
```
"""

ground_truth_field_prompt = (
    "\\nInclude supporting evidence only if strictly necessary (e.g., short relevant code snippets)."
    "\\nPlace all evidence, including code snippets or repository-specific knowledge, into this field."
    "\\nKeep this field factual and complete."
    "\\nDO NOT introduce any external information, guesses, or assumptions."
    "\\nIf no supporting information can be found within the repository for the query, just state in this field that not enough information from the code snippets."
)

answer_field_prompt = (
    "\\nProvide the final answer concisely and directly, without code snippets, extra explanations or commentary."
    "\\nIf no supporting code snippets or repository-specific knowledge can be found within the repository for the question, directly answer with your own knowledge."
)

ANSWER_FORMAT_INSTRUCTION = f"""

Return your answer strictly in valid JSON format. The JSON must use double quotes (\") for keys and string values. "
Escape all newlines inside strings as \\n. Do NOT include Python-style single quotes or unescaped line breaks.

The JSON format should be exactly:

{{
    "thought": "The thought process of the answer.",
    "ground_truth": "{ground_truth_field_prompt}",
    "answer": "{answer_field_prompt}"
}}
"""

# JSON schema passed to Ollama's "format" option (LLM_FORCE_JSON).
ANSWER_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "ground_truth": {"type": "string"},
        "answer": {"type": "string"},
    },
    "required": ["thought", "ground_truth", "answer"],
}

# --- Judging -------------------------------------------------------------------

SCORE_DIMENSIONS = ["correctness", "completeness", "relevance", "clarity", "reasoning"]

# Filled with str.format(question=..., reference=..., candidate=...).
JUDGE_PROMPT_TEMPLATE = """You are a STRICT and RIGOROUS evaluator. You must rate the candidate answer STRICTLY against the reference answer. Be CONSERVATIVE with high scores - only award high scores (16-20) when the candidate answer is truly excellent and closely matches the reference answer in quality and content.

CRITICAL EVALUATION PRINCIPLES:
1. Compare the candidate answer DIRECTLY with the reference answer point by point
2. Any deviation, omission, or inaccuracy should result in score reduction
3. High scores (16-20) should be RARE - reserve them only for answers that are nearly perfect
4. Be strict about factual accuracy - even minor errors should lower the correctness score
5. Missing key points from the reference answer should significantly reduce completeness score
6. Vague or imprecise language should lower clarity scores
7. When in doubt between two score ranges, choose the LOWER one

Evaluation Criteria and Scoring Guidelines (each scored 1 to 20, total score 100):
        1. Correctness (STRICT - penalize any inaccuracies):
            20 — ONLY if completely correct with ALL core points and details accurate, matching reference answer precisely
            16-19 — Mostly correct but must have only TRIVIAL inaccuracies; any noticeable error reduces to 15 or below
            12-15 — Partially correct; has some errors or omissions that affect understanding; main points may be accurate but details are wrong
            8-11 — Several errors or ambiguities that significantly affect understanding of core information
            4-7 — Many errors; misleading or fails to convey key information correctly
            1-3 — Serious errors; completely wrong or misleading
        2. Completeness (STRICT - penalize missing information):
            20 — ONLY if covers ALL key points from reference answer without ANY omission; must match reference in depth
            16-19 — Covers most key points but missing some non-trivial information; minor omissions are acceptable
            12-15 — Missing several important key points; content is noticeably incomplete compared to reference
            8-11 — Important information largely missing; content is one-sided or superficial
            4-7 — Covers very little relevant information; seriously incomplete
            1-3 — Covers almost no relevant information; completely incomplete
        3. Relevance (STRICT - penalize off-topic content):
            20 — ONLY if content is fully focused on question topic with NO irrelevant information whatsoever
            16-19 — Mostly focused but may have minor peripheral information; any significant off-topic content reduces score
            12-15 — Generally on topic but contains some off-topic content that detracts from answer
            8-11 — Topic not sufficiently focused; contains considerable off-topic or tangential content
            4-7 — Content deviates from topic; includes excessive irrelevant information
            1-3 — Majority of content irrelevant to the question
        4. Clarity (STRICT - penalize unclear expression):
            20 — ONLY if language is exceptionally fluent, clear, and precise; very easy to understand without any ambiguity
            16-19 — Mostly fluent and clear but may have minor unclear points; any significant ambiguity reduces score
            12-15 — Generally clear but some expressions are unclear or not concise; may require effort to understand
            8-11 — Expression somewhat awkward; has ambiguity or lacks fluency that hinders understanding
            4-7 — Language obscure; sentences are not smooth; significantly hinders understanding
            1-3 — Expression confusing; very difficult to understand
        5. Reasoning (STRICT - penalize weak logic):
            20 — ONLY if reasoning is exceptionally clear, logical, and well-structured; argumentation is excellent and matches reference quality
            16-19 — Reasoning is clear and logical with solid argumentation; minor logical gaps may exist
            12-15 — Reasoning generally reasonable but has noticeable logical jumps or organization issues
            8-11 — Reasoning is average; has logical jumps or organization problems that affect understanding
            4-7 — Reasoning unclear; lacks logical order; difficult to follow
            1-3 — No clear reasoning; logic is chaotic

INPUT:
    Question:{question}
    Reference Answer:{reference}
    Candidate Answer:{candidate}

OUTPUT:
    Please output ONLY a JSON object with 5 integer fields in the range [1,20], corresponding
    to the evaluation scores:
        {{
        "correctness": <1-20>,
        "completeness": <1-20>,
        "relevance": <1-20>,
        "clarity": <1-20>,
        "reasoning": <1-20>
        }}

SCORING INSTRUCTIONS:
- Read the reference answer carefully and identify ALL key points, details, and structure
- Compare the candidate answer systematically against the reference answer
- For each criterion, start with a conservative score and only increase if the candidate truly deserves it
- If the candidate answer is significantly shorter, less detailed, or less precise than the reference, reduce scores accordingly
- If the candidate answer contains information not in the reference (unless it's clearly relevant and accurate), consider reducing relevance score
- When scoring, ask yourself: "Does this candidate answer match the quality and completeness of the reference answer?" If not, reduce scores
- Average or mediocre answers should receive scores in the 8-15 range, not higher
- Only truly excellent answers that closely match the reference should receive 16-20 scores

REQUIREMENT:
    No explanation, no extra text, no formatting other than valid JSON. Be strict and conservative with your scores."""

# JSON schema for a local ("ollama") judge, so its output always parses.
JUDGE_JSON_SCHEMA = {
    "type": "object",
    "properties": {dim: {"type": "integer", "minimum": 1, "maximum": 20} for dim in SCORE_DIMENSIONS},
    "required": SCORE_DIMENSIONS,
}
