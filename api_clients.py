"""Explicit, no-retry HTTP adapters for Gemini, Groq and Perplexity.

Importing this module performs no network activity. Calls occur only when
request_answer() is invoked by the experiment runner.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import requests
import toml

import config
from config import SYSTEM_PROMPT


def _api_key(name: str) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    # Then the local .streamlit/secrets.toml file (never committed).
    local_secrets = Path(__file__).parent / ".streamlit" / "secrets.toml"
    try:
        value = toml.loads(local_secrets.read_text(encoding="utf-8")).get(name)
        if value:
            return value
    except (OSError, toml.TomlDecodeError):
        pass
    # Finally, Streamlit's own secrets store when running inside Streamlit.
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:
        return None


def _post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int) -> tuple[dict[str, Any], float, str]:
    started = time.perf_counter()
    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    elapsed = time.perf_counter() - started
    request_id = response.headers.get("x-request-id") or response.headers.get("request-id", "")
    if response.status_code >= 400:
        # Keep the provider's diagnostic text with the failed record, while
        # never logging request headers (which contain the API credential).
        diagnostic = " ".join(response.text.split())[:600]
        raise requests.HTTPError(
            f"HTTP {response.status_code}; request_id={request_id}; provider_error={diagnostic}",
            response=response,
        )
    return response.json(), elapsed, request_id


def request_answer(provider: str, model_id: str, query: str, *,
                   temperature: float = config.TEMPERATURE,
                   max_output_tokens: int | None = config.MAX_OUTPUT_TOKENS,
                   timeout: int = config.REQUEST_TIMEOUT_SECONDS,
                   perplexity_web_search: bool = config.PERPLEXITY_WEB_SEARCH,
                   system_prompt: str | None = SYSTEM_PROMPT) -> dict[str, Any]:
    """Make exactly one provider request; errors are raised and never retried.

    Defaults come from config.py (temperature 0.2, 512 output tokens).
    Pass system_prompt=None to send the query without a system prompt.
    """
    provider = provider.lower()
    if provider == "google":
        key = _api_key(config.API_KEY_NAMES["google"])
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY in the process environment before running.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
        generation_config: dict[str, Any] = {"temperature": temperature}
        if max_output_tokens is not None:
            generation_config["maxOutputTokens"] = max_output_tokens
        data, elapsed, request_id = _post(
            url, {"x-goog-api-key": key, "Content-Type": "application/json"},
            {**({"system_instruction": {"parts": [{"text": system_prompt}]}} if system_prompt else {}),
             "contents": [{"role": "user", "parts": [{"text": query}]}],
             "generationConfig": generation_config}, timeout)
        candidates = data.get("candidates") or []
        text = "".join(part.get("text", "") for part in (candidates[0].get("content", {}).get("parts", []) if candidates else []))
        if not text:
            raise ValueError("Google response contained no candidate text.")
        usage = data.get("usageMetadata") or {}
        return {"text": text, "returned_model": data.get("modelVersion", model_id), "usage": usage,
                "response_id": "", "request_id": request_id, "endpoint": url, "duration_seconds": elapsed,
                "provider_response_json": data}

    if provider == "groq":
        key = _api_key(config.API_KEY_NAMES["groq"])
        if not key:
            raise RuntimeError("Set GROQ_API_KEY in the process environment before running.")
        url = "https://api.groq.com/openai/v1/chat/completions"
        messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + \
                   [{"role": "user", "content": query}]
        payload = {"model": model_id, "messages": messages, "temperature": temperature}
        if max_output_tokens is not None:
            payload["max_completion_tokens"] = max_output_tokens
        data, elapsed, request_id = _post(url, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, payload, timeout)
        choices = data.get("choices") or []
        text = choices[0].get("message", {}).get("content", "") if choices else ""
        if not text:
            raise ValueError("Groq response contained no answer text.")
        return {"text": text, "returned_model": data.get("model", model_id), "usage": data.get("usage", {}),
                "response_id": data.get("id", ""), "request_id": request_id, "endpoint": url, "duration_seconds": elapsed,
                "provider_response_json": data}

    if provider == "perplexity":
        key = _api_key(config.API_KEY_NAMES["perplexity"])
        if not key:
            raise RuntimeError("Set PERPLEXITY_API_KEY in the process environment before running.")
        url = "https://api.perplexity.ai/v1/agent"
        payload: dict[str, Any] = {"model": model_id, "input": query,
                                   "temperature": temperature}
        if system_prompt:
            payload["instructions"] = system_prompt
        if max_output_tokens is not None:
            payload["max_output_tokens"] = max_output_tokens
        if perplexity_web_search:
            payload["tools"] = [{"type": "web_search"}]
            payload["max_tool_calls"] = config.PERPLEXITY_MAX_TOOL_CALLS
        data, elapsed, request_id = _post(url, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, payload, timeout)
        # The Agent API can return HTTP 200 for failed or cancelled model runs.
        # Check the response lifecycle explicitly before accepting output text.
        api_status = data.get("status", "")
        if api_status in {"failed", "cancelled"}:
            error = data.get("error") or {}
            message = error.get("message", "") if isinstance(error, dict) else str(error)
            raise RuntimeError(f"Perplexity run {api_status}: {message[:400]}")
        pieces = []
        for item in data.get("output", []) if isinstance(data.get("output"), list) else []:
            for content in item.get("content", []) if isinstance(item, dict) else []:
                if content.get("type") in ("text", "output_text"):
                    pieces.append(content.get("text", ""))
        text = "\n".join(x for x in pieces if x)
        if not text:
            raise ValueError("Perplexity response contained no output text; inspect provider schema before use.")
        return {"text": text, "returned_model": data.get("model", model_id), "usage": data.get("usage", {}),
                "response_id": data.get("id", ""), "request_id": request_id, "endpoint": url,
                "api_status": api_status, "duration_seconds": elapsed,
                "provider_response_json": data}

    raise ValueError(f"Unsupported provider: {provider}")
