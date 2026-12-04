"""Small client for the local Ollama server (native REST API)."""

import requests

import config


class OllamaError(RuntimeError):
    """Ollama is unreachable or rejected a request; the message says what to do."""


def _request(method: str, path: str, payload: dict | None = None) -> dict:
    url = f"{config.OLLAMA_BASE_URL.rstrip('/')}{path}"
    try:
        response = requests.request(
            method, url, json=payload, timeout=(5, config.OLLAMA_TIMEOUT_SECONDS)
        )
    except requests.ConnectionError as exc:
        raise OllamaError(
            f"Can't reach Ollama at {config.OLLAMA_BASE_URL}. Start the Ollama app "
            "(or run `ollama serve`) and try again."
        ) from exc
    except requests.Timeout as exc:
        raise OllamaError(
            f"Ollama didn't answer within {config.OLLAMA_TIMEOUT_SECONDS} s "
            "(raise OLLAMA_TIMEOUT_SECONDS in config.py)."
        ) from exc

    model = (payload or {}).get("model")
    if response.status_code == 404 and model:
        raise OllamaError(f'Model "{model}" is not downloaded. Run: ollama pull {model}')
    if not response.ok:
        try:
            detail = response.json().get("error", response.text)
        except ValueError:
            detail = response.text
        raise OllamaError(f"Ollama error (HTTP {response.status_code}): {detail}")
    return response.json()


def _with_tag(name: str) -> str:
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


def local_models() -> dict[str, str]:
    """Downloaded models -> digest (recorded with each run for reproducibility)."""
    data = _request("GET", "/api/tags")
    return {
        _with_tag(m.get("name") or m.get("model", "")): m.get("digest", "")
        for m in data.get("models", [])
    }


def require_models(names: list[str]) -> dict[str, str]:
    """Fails with the exact `ollama pull` commands if a model is missing."""
    available = local_models()
    missing = [n for n in names if _with_tag(n) not in available]
    if missing:
        commands = "\n".join(f"  ollama pull {n}" for n in missing)
        raise OllamaError(f"These models are not downloaded in Ollama yet:\n{commands}")
    return {n: available[_with_tag(n)] for n in names}


def embed(model: str, texts: list[str], num_ctx: int) -> list[list[float]]:
    data = _request(
        "POST",
        "/api/embed",
        {
            "model": model,
            "input": texts,
            "truncate": True,  # longer inputs are cut to num_ctx tokens
            "keep_alive": config.OLLAMA_KEEP_ALIVE,
            "options": {"num_ctx": num_ctx},
        },
    )
    vectors = data.get("embeddings") or []
    if len(vectors) != len(texts):
        raise OllamaError(f"Ollama returned {len(vectors)} embeddings for {len(texts)} texts.")
    return vectors


def chat(
    model: str,
    messages: list[dict],
    options: dict,
    think: bool = False,
    json_schema: dict | None = None,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        # Thinking-capable models (Qwen3, Qwen3.5, ...) think by default.
        # Ollama only rejects think=true for models that can't think, so
        # think=false is safe for any model.
        "think": think,
        "keep_alive": config.OLLAMA_KEEP_ALIVE,
        "options": options,
    }
    if json_schema is not None:
        payload["format"] = json_schema
    return _request("POST", "/api/chat", payload)
