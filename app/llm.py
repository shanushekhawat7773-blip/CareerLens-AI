"""Swappable LLM provider factory with timeout handling, retry logic, and cost tracking."""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from typing import Any, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)

# Approximate per-1M-token USD pricing for logging (local Ollama is strictly $0.00).
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # (input_usd_per_1m, output_usd_per_1m)
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-pro": (1.25, 5.00),
}


class LLMCallError(RuntimeError):
    """Raised when an LLM invocation fails after retries or times out."""


@dataclass
class LLMCallResult:
    parsed: Any
    input_tokens: int
    output_tokens: int
    cost_usd: float
    duration_ms: float
    retries_used: int
    provider: str
    model: str


def estimate_cost_usd(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """Compute estimated USD cost for a call; local Ollama is always $0.00."""
    if provider == "ollama":
        return 0.0
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.0, 0.0))
    return round((input_tokens / 1_000_000) * in_price + (output_tokens / 1_000_000) * out_price, 6)


def estimate_tokens(text: str) -> int:
    """Rough char-based token estimate used only when provider omits usage metadata."""
    return max(1, len(text) // 4) if text else 0


def active_model_name(settings: Settings | None = None) -> tuple[str, str]:
    """Return (provider, model_name) from current settings."""
    cfg = settings or get_settings()
    if cfg.llm_provider == "ollama":
        return "ollama", cfg.ollama_model
    if cfg.llm_provider == "openai":
        return "openai", cfg.openai_model
    if cfg.llm_provider == "anthropic":
        return "anthropic", cfg.anthropic_model
    return "gemini", cfg.gemini_model


def build_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Instantiate the configured LangChain ChatModel provider.

    Provider is switched purely through LLM_PROVIDER in .env.
    Optional cloud packages are imported lazily so Ollama-only installs stay light.
    """
    cfg = settings or get_settings()
    provider = cfg.llm_provider

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=cfg.ollama_model,
            base_url=cfg.ollama_base_url,
            temperature=cfg.llm_temperature,
        )

    if provider == "openai":
        if not cfg.openai_api_key:
            raise LLMCallError("OPENAI_API_KEY is missing in .env.")
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise LLMCallError(
                "langchain-openai is not installed. Run: pip install langchain-openai"
            ) from exc
        return ChatOpenAI(
            model=cfg.openai_model,
            api_key=cfg.openai_api_key,
            temperature=cfg.llm_temperature,
            timeout=cfg.llm_timeout_seconds,
            max_retries=1,
        )

    if provider == "anthropic":
        if not cfg.anthropic_api_key:
            raise LLMCallError("ANTHROPIC_API_KEY is missing in .env.")
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            raise LLMCallError(
                "langchain-anthropic is not installed. Run: pip install langchain-anthropic"
            ) from exc
        return ChatAnthropic(
            model=cfg.anthropic_model,
            api_key=cfg.anthropic_api_key,
            temperature=cfg.llm_temperature,
            timeout=cfg.llm_timeout_seconds,
            max_retries=1,
        )

    if provider == "gemini":
        if not cfg.google_api_key:
            raise LLMCallError("GOOGLE_API_KEY is missing in .env.")
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise LLMCallError(
                "langchain-google-genai is not installed. Run: pip install langchain-google-genai"
            ) from exc
        return ChatGoogleGenerativeAI(
            model=cfg.gemini_model,
            google_api_key=cfg.google_api_key,
            temperature=cfg.llm_temperature,
            timeout=cfg.llm_timeout_seconds,
        )

    raise LLMCallError(f"Unsupported LLM_PROVIDER: {provider}")


def _extract_json_object(text: str) -> str:
    """Pull the first JSON object from a raw LLM string (handles markdown fences)."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _extract_token_usage(raw_message: Any, prompt_text: str, output_text: str) -> tuple[int, int]:
    """Read token counts from LangChain AIMessage metadata when available."""
    usage = getattr(raw_message, "usage_metadata", None)
    if isinstance(usage, dict):
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        if in_tok > 0 or out_tok > 0:
            return in_tok, out_tok
    return estimate_tokens(prompt_text), estimate_tokens(output_text)


def invoke_structured(
    schema: type[T],
    system_prompt: str,
    user_prompt: str,
    llm: BaseChatModel | None = None,
    settings: Settings | None = None,
) -> LLMCallResult:
    """Invoke an LLM with strict Pydantic structured output, timeout, and bounded retries.

    First uses LangChain's native `.with_structured_output(schema, include_raw=True)`.
    If a local model returns malformed JSON or doesn't support strict schema decoding,
    falls back to parsing JSON text into `schema` before failing cleanly.
    """
    cfg = settings or get_settings()
    provider, model_name = active_model_name(cfg)
    client = llm if llm is not None else build_chat_model(cfg)
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    prompt_combined = f"{system_prompt}\n{user_prompt}"

    max_attempts = max(1, cfg.llm_max_retries + 1)
    last_error: Exception | None = None
    t0 = time.perf_counter()

    for attempt in range(1, max_attempts + 1):
        try:
            def _run_call() -> Any:
                structured = client.with_structured_output(schema, include_raw=True)
                return structured.invoke(messages)

            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(_run_call)
                try:
                    response = future.result(timeout=cfg.llm_timeout_seconds)
                except FuturesTimeoutError as exc:
                    raise LLMCallError(
                        f"LLM call timed out after {cfg.llm_timeout_seconds}s "
                        f"(provider={provider}, model={model_name})."
                    ) from exc

            if isinstance(response, dict) and "parsed" in response:
                parsed = response.get("parsed")
                raw_msg = response.get("raw")
                parse_err = response.get("parsing_error")
                raw_text = getattr(raw_msg, "content", "") if raw_msg is not None else ""
                if parsed is not None and parse_err is None:
                    in_tok, out_tok = _extract_token_usage(raw_msg, prompt_combined, str(raw_text))
                    cost = estimate_cost_usd(provider, model_name, in_tok, out_tok)
                    return LLMCallResult(
                        parsed=parsed,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        cost_usd=cost,
                        duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                        retries_used=attempt - 1,
                        provider=provider,
                        model=model_name,
                    )
                # Try recovering valid JSON object from raw message content
                if isinstance(raw_text, str) and raw_text.strip():
                    recovered = schema.model_validate(json.loads(_extract_json_object(raw_text)))
                    in_tok, out_tok = _extract_token_usage(raw_msg, prompt_combined, raw_text)
                    cost = estimate_cost_usd(provider, model_name, in_tok, out_tok)
                    return LLMCallResult(
                        parsed=recovered,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        cost_usd=cost,
                        duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                        retries_used=attempt - 1,
                        provider=provider,
                        model=model_name,
                    )
                raise ValueError(f"Structured output parsing failed: {parse_err}")

            # Handle direct Pydantic return (e.g., simplified test doubles)
            if isinstance(response, schema):
                in_tok = estimate_tokens(prompt_combined)
                out_tok = estimate_tokens(response.model_dump_json())
                return LLMCallResult(
                    parsed=response,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=estimate_cost_usd(provider, model_name, in_tok, out_tok),
                    duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                    retries_used=attempt - 1,
                    provider=provider,
                    model=model_name,
                )

            raise ValidationError.from_exception_data(schema.__name__, [])
        except Exception as exc:
            last_error = exc
            if attempt < max_attempts:
                time.sleep(min(1.5 * attempt, 3.0))
                continue

    raise LLMCallError(
        f"LLM structured call failed after {max_attempts} attempt(s) "
        f"(provider={provider}, model={model_name}): {last_error}"
    ) from last_error
