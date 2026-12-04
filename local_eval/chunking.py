"""Chunking: how each source file is cut into the pieces that get embedded.

config.CHUNK_STRATEGY selects one of two strategies:

sliding_window
    Overlapping windows of CHUNK_LINES lines (paper: 500 lines with a
    100-line overlap; a shorter file is one window).

function
    One chunk per function and per method, with exact boundaries from
    Python's own syntax tree (``ast``): decorators and the comment lines right
    above a function belong to it, a nested function stays inside the one
    that contains it. The code between functions (imports, class headers with
    their docstrings and attributes, module-level statements) becomes chunks
    of its own, so no line is lost. A piece longer than FUNCTION_MAX_LINES is
    cut into pieces of that size.
    This is the same chunking as the "Function" switch of the RAG app
    (rag-based-ai-assistant/backend/app/rag/text_splitter.py). The one
    difference: a file that doesn't parse is cut into FUNCTION_MAX_LINES-line
    pieces here, while the app hands it to langchain's language-aware
    splitter - in the 15 benchmark repositories that is 14 of about 12,000
    files, all deliberately broken test fixtures (e.g. syntax_error.py).
"""

import ast
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import config

STRATEGIES = ("sliding_window", "function")


@dataclass
class Chunk:
    path: str        # relative to the repository root, with "/" separators
    start_line: int  # 1-based, inclusive
    end_line: int    # 1-based, inclusive
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def window_bounds(line_count: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """(start, end) 0-based, end exclusive. The last window always reaches the end of the file."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("CHUNK_LINES must be > 0 and 0 <= CHUNK_OVERLAP_LINES < CHUNK_LINES.")
    if line_count <= size:
        return [(0, line_count)]
    step = size - overlap
    bounds = []
    start = 0
    while True:
        end = min(start + size, line_count)
        bounds.append((start, end))
        if end >= line_count:
            return bounds
        start += step


def source_files(repo_dir: Path) -> list[Path]:
    extensions = {e.lower() for e in config.FILE_EXTENSIONS}
    excluded = set(config.EXCLUDE_DIRS)
    files = []
    for path in repo_dir.rglob("*"):
        relative = path.relative_to(repo_dir)
        if any(part in excluded for part in relative.parts[:-1]):
            continue
        if path.is_file() and path.suffix.lower() in extensions:
            if path.stat().st_size <= config.MAX_FILE_BYTES:
                files.append(path)
    return sorted(files)


# --- Sliding window ------------------------------------------------------------------


def _sliding_window_chunks(relative: str, text: str) -> list[Chunk]:
    lines = text.splitlines()
    return [
        Chunk(relative, start + 1, end, "\n".join(lines[start:end]))
        for start, end in window_bounds(len(lines), config.CHUNK_LINES, config.CHUNK_OVERLAP_LINES)
    ]


# --- Function chunking -----------------------------------------------------------------

_FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)


def _lines_of(text: str) -> list[str]:
    """Lines split on "\\n" only - the way ast and GitHub number them."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # a final "\n" ends the last line, it doesn't start a new one
    return lines


def _function_ranges(body: list[ast.stmt]) -> list[tuple[int, int]]:
    """(start, end), 1-based inclusive, of every function and method in
    ``body``, decorators included. Descends into classes and if/try/with
    blocks, not into functions (a nested function stays part of its parent)."""

    ranges: list[tuple[int, int]] = []
    for node in body:
        if isinstance(node, _FUNCTION_NODES):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            ranges.append((start, node.end_lineno or node.lineno))
        elif isinstance(node, ast.ClassDef):
            ranges.extend(_function_ranges(node.body))
        elif isinstance(node, ast.If):
            ranges.extend(_function_ranges(node.body))
            ranges.extend(_function_ranges(node.orelse))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            ranges.extend(_function_ranges(node.body))
        elif isinstance(node, ast.Try) or type(node).__name__ == "TryStar":
            ranges.extend(_function_ranges(node.body))
            for handler in node.handlers:
                ranges.extend(_function_ranges(handler.body))
            ranges.extend(_function_ranges(node.orelse))
            ranges.extend(_function_ranges(node.finalbody))
    return ranges


def function_chunk_ranges(text: str) -> list[tuple[int, int]] | None:
    """Line ranges (1-based, inclusive) of the function-level chunks of a
    Python file, or None if it doesn't parse."""

    try:
        with warnings.catch_warnings():
            # Python 3.12+ warns about every invalid escape sequence in the code
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None

    lines = _lines_of(text)
    line_count = len(lines)

    # 1. Functions and methods, each with the comment lines right above it.
    units: list[tuple[int, int]] = []
    previous_end = 0
    for start, end in sorted(_function_ranges(tree.body)):
        end = min(end, line_count)
        while start - 1 > previous_end and lines[start - 2].strip().startswith("#"):
            start -= 1
        units.append((start, end))
        previous_end = end

    # 2. Everything between them: contiguous runs of the remaining lines,
    #    without blank lines at either end.
    covered = [False] * (line_count + 1)
    for start, end in units:
        for line in range(start, end + 1):
            covered[line] = True

    pieces = list(units)
    run_start = None
    for line in range(1, line_count + 2):
        if line <= line_count and not covered[line]:
            if run_start is None:
                run_start = line
            continue
        if run_start is not None:
            start, end = run_start, line - 1
            while start <= end and not lines[start - 1].strip():
                start += 1
            while end >= start and not lines[end - 1].strip():
                end -= 1
            if start <= end:
                pieces.append((start, end))
            run_start = None

    # 3. Pieces longer than FUNCTION_MAX_LINES are cut to that size.
    ranges = []
    for start, end in sorted(pieces):
        for window_start, window_end in window_bounds(end - start + 1, config.FUNCTION_MAX_LINES, 0):
            ranges.append((start + window_start, start + window_end - 1))
    return ranges


def _function_chunks(relative: str, text: str) -> list[Chunk]:
    lines = _lines_of(text)
    ranges = function_chunk_ranges(text)
    if ranges is None:  # doesn't parse: plain FUNCTION_MAX_LINES-line pieces
        ranges = [
            (start + 1, end)
            for start, end in window_bounds(len(lines), config.FUNCTION_MAX_LINES, 0)
        ]
    chunks = []
    for start, end in ranges:
        chunk_text = "\n".join(lines[start - 1 : end])
        if chunk_text.strip():
            chunks.append(Chunk(relative, start, end, chunk_text))
    return chunks


# --- Entry point -----------------------------------------------------------------------


def chunk_repository(repo_dir: Path) -> list[Chunk]:
    if config.CHUNK_STRATEGY not in STRATEGIES:
        raise ValueError(f"CHUNK_STRATEGY must be one of {STRATEGIES}, not {config.CHUNK_STRATEGY!r}.")
    if config.CHUNK_STRATEGY == "function" and config.FUNCTION_MAX_LINES < 1:
        raise ValueError("FUNCTION_MAX_LINES must be at least 1.")

    chunks = []
    for path in source_files(repo_dir):
        raw = path.read_bytes()
        if b"\x00" in raw:
            continue  # binary file with a source extension
        text = raw.decode("utf-8", errors="replace")
        if not text.strip():
            continue  # empty file (e.g. an empty __init__.py)
        relative = path.relative_to(repo_dir).as_posix()
        if config.CHUNK_STRATEGY == "function":
            chunks.extend(_function_chunks(relative, text))
        else:
            chunks.extend(_sliding_window_chunks(relative, text))
    return chunks
