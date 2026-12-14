"""LLM provider factory, live status probe, and structured-output retry helper."""

from __future__ import annotations

import time
from typing import Any, Type, TypeVar

import requests
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from src.config.settings import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


_THINKING_MODEL_MARKERS = ("qwen3", "deepseek", "qwq")


def _is_thinking_ollama_model(model_name: str) -> bool:
    lower = model_name.lower()
    return any(marker in lower for marker in _THINKING_MODEL_MARKERS)


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Create configured chat model (Ollama or OpenRouter) behind BaseChatModel."""
    cfg = settings or get_settings()
    cfg.validate_llm()
    if cfg.llm_provider == "openrouter":
        return ChatOpenAI(
            model=cfg.openrouter_model,
            api_key=cfg.openrouter_api_key,
            base_url=cfg.openrouter_base_url,
            temperature=cfg.llm_temperature,
            timeout=cfg.llm_timeout,
            max_retries=cfg.llm_max_retries,
            max_tokens=700,
        )
    ollama_kwargs: dict[str, Any] = {
        "model": cfg.ollama_model,
        "base_url": cfg.ollama_base_url,
        "temperature": cfg.llm_temperature,
        "num_predict": 512,
        "client_kwargs": {"timeout": cfg.llm_timeout},
    }
    # Only send reasoning=False to thinking models; non-thinking models (e.g. llama3.1) may reject 'think=False'
    if _is_thinking_ollama_model(cfg.ollama_model):
        ollama_kwargs["reasoning"] = False
    return ChatOllama(**ollama_kwargs)


def check_llm_status(settings: Settings | None = None) -> dict[str, Any]:
    """Probe active LLM provider connectivity (Ollama or OpenRouter) in <=3s."""
    cfg = settings or get_settings()
    t0 = time.perf_counter()
    if cfg.llm_provider == "ollama":
        try:
            resp = requests.get(f"{cfg.ollama_base_url.rstrip('/')}/api/tags", timeout=2.5)
            latency_ms = int((time.perf_counter() - t0) * 1000)
            if resp.status_code != 200:
                return {"ok": False, "provider": "ollama", "model": cfg.ollama_model, "detail": f"HTTP {resp.status_code}", "latency_ms": latency_ms}
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            has_model = any(cfg.ollama_model == m or m.startswith(f"{cfg.ollama_model}:") for m in models)
            return {
                "ok": has_model,
                "provider": "ollama",
                "model": cfg.ollama_model,
                "detail": "Ready" if has_model else f"Model '{cfg.ollama_model}' not pulled",
                "latency_ms": latency_ms,
                "available_models": models,
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "provider": "ollama", "model": cfg.ollama_model, "detail": str(exc)[:80], "latency_ms": None}

    if not cfg.openrouter_api_key:
        return {"ok": False, "provider": "openrouter", "model": cfg.openrouter_model, "detail": "Missing OPENROUTER_API_KEY", "latency_ms": None}
    try:
        resp = requests.get(
            f"{cfg.openrouter_base_url.rstrip('/')}/key",
            headers={"Authorization": f"Bearer {cfg.openrouter_api_key}"},
            timeout=3.0,
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        ok = resp.status_code == 200
        return {
            "ok": ok,
            "provider": "openrouter",
            "model": cfg.openrouter_model,
            "detail": "Connected" if ok else f"HTTP {resp.status_code}",
            "latency_ms": latency_ms,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "provider": "openrouter", "model": cfg.openrouter_model, "detail": str(exc)[:80], "latency_ms": None}


def invoke_structured(
    llm: BaseChatModel,
    schema: Type[T],
    messages: list[BaseMessage],
    max_retries: int = 2,
) -> T:
    """Invoke LLM with Pydantic structured output and bounded retry on malformed output."""
    structured = llm.with_structured_output(schema)
    last_err: Exception | None = None
    attempt_messages = list(messages)
    for _ in range(max_retries + 1):
        try:
            result = structured.invoke(attempt_messages)
            return result if isinstance(result, schema) else schema.model_validate(result)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            attempt_messages = attempt_messages + [
                HumanMessage(
                    content=(
                        f"Your previous response failed schema validation ({exc}). "
                        f"Return valid JSON matching {schema.__name__} strictly."
                    )
                )
            ]
    raise RuntimeError(f"Structured output failed for {schema.__name__}: {last_err}")
