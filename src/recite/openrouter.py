"""OpenRouter API client for ReCITE benchmark."""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass
from typing import Any

import aiohttp
from dotenv import load_dotenv

load_dotenv(override=True)

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_TIMEOUT = 1800  # 30 minutes for very long CoT
DEFAULT_MAX_CONCURRENT = 100
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BASE_SECONDS = 1.0
DEFAULT_RETRY_MAX_SECONDS = 10.0
DEFAULT_CONTEXT_BUFFER = 256

_OPENROUTER_SEMAPHORE: asyncio.Semaphore | None = None


class OpenRouterModelUnavailable(RuntimeError):
    """Raised when OpenRouter reports a model has no available endpoints."""

    def __init__(self, model: str, message: str) -> None:
        super().__init__(message)
        self.model = model


def _get_openrouter_semaphore() -> asyncio.Semaphore:
    global _OPENROUTER_SEMAPHORE
    if _OPENROUTER_SEMAPHORE is None:
        limit = int(os.getenv("OPENROUTER_MAX_CONCURRENT", str(DEFAULT_MAX_CONCURRENT)))
        if limit < 1:
            limit = 1
        _OPENROUTER_SEMAPHORE = asyncio.Semaphore(limit)
    return _OPENROUTER_SEMAPHORE


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    if retry_after:
        try:
            return float(retry_after)
        except ValueError:
            pass
    base = float(os.getenv("OPENROUTER_RETRY_BASE_SECONDS", str(DEFAULT_RETRY_BASE_SECONDS)))
    max_delay = float(os.getenv("OPENROUTER_RETRY_MAX_SECONDS", str(DEFAULT_RETRY_MAX_SECONDS)))
    return min(max_delay, base * (2 ** attempt))


def _context_limited_max_tokens(message: str, current_max_tokens: int) -> int | None:
    max_match = re.search(r"maximum context length is (\\d+) tokens", message)
    if not max_match:
        return None
    max_context = int(max_match.group(1))

    input_tokens = None
    output_tokens = None
    io_match = re.search(r"\\((\\d+) of text input, (\\d+) in the output\\)", message)
    if io_match:
        input_tokens = int(io_match.group(1))
        output_tokens = int(io_match.group(2))
    else:
        requested_match = re.search(r"requested about (\\d+) tokens", message)
        if requested_match:
            requested_total = int(requested_match.group(1))
            output_tokens = current_max_tokens
            input_tokens = max(requested_total - output_tokens, 0)

    if input_tokens is None:
        return None

    buffer = int(os.getenv("OPENROUTER_CONTEXT_BUFFER", str(DEFAULT_CONTEXT_BUFFER)))
    available = max_context - input_tokens - buffer
    if available < 1:
        return 0
    if output_tokens is not None:
        available = min(available, output_tokens)
    return min(available, current_max_tokens)


@dataclass
class LLMResponse:
    """Response from an LLM API call."""
    answer: str | None
    reasoning: str | None
    finish_reason: str
    usage: dict[str, Any] | None = None
    cost: float | None = None


def _load_extra_body() -> dict[str, Any] | None:
    raw = os.getenv("OPENROUTER_EXTRA_BODY")
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("OPENROUTER_EXTRA_BODY must be valid JSON") from exc


def _merge_usage(total: dict[str, Any] | None, update: dict[str, Any] | None) -> dict[str, Any] | None:
    if not update:
        return total
    if not total:
        return dict(update)

    merged = dict(total)
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        val = update.get(key)
        if isinstance(val, (int, float)):
            merged[key] = (merged.get(key) or 0) + val
    for key, val in update.items():
        merged.setdefault(key, val)
    return merged


def _extract_cost(data: dict[str, Any]) -> float | None:
    for key in ("cost", "total_cost", "cost_usd", "total_cost_usd"):
        val = data.get(key)
        if isinstance(val, (int, float)):
            return float(val)
    return None


async def call_openrouter(
    messages: list[dict[str, str]],
    model: str,
    temperature: float | None = None,
    max_tokens: int = 100000,
    include_reasoning: bool = True,
    extra_body: dict[str, Any] | None = None,
) -> LLMResponse:
    """Call the OpenRouter API.

    Args:
        messages: List of message dicts with 'role' and 'content'
        model: Model identifier (e.g., "deepseek/deepseek-r1")
        temperature: Sampling temperature (omit to use provider default)
        max_tokens: Maximum tokens to generate
        include_reasoning: Whether to request reasoning output

    Returns:
        LLMResponse with answer, reasoning, and finish_reason

    Raises:
        ValueError: If API key not found
        RuntimeError: If API request fails
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not found in environment variables")

    timeout = aiohttp.ClientTimeout(total=DEFAULT_TIMEOUT)
    max_retries = int(os.getenv("OPENROUTER_MAX_RETRIES", str(DEFAULT_MAX_RETRIES)))
    semaphore = _get_openrouter_semaphore()
    attempt = 0
    current_max_tokens = max_tokens

    while True:
        try:
            async with semaphore:
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    payload: dict[str, Any] = {
                        "model": model,
                        "messages": messages,
                        "max_tokens": current_max_tokens,
                    }
                    if temperature is not None:
                        payload["temperature"] = temperature
                    merged_extra = extra_body or _load_extra_body()
                    if merged_extra:
                        payload.update(merged_extra)
                    if include_reasoning:
                        payload["include_reasoning"] = True

                    async with session.post(
                        url=OPENROUTER_API_URL,
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json",
                        },
                        json=payload,
                    ) as response:
                        if response.status == 200:
                            data = await response.json()
                            message = data["choices"][0]["message"]

                            return LLMResponse(
                                answer=message.get("content"),
                                reasoning=message.get("reasoning"),
                                finish_reason=data["choices"][0]["finish_reason"],
                                usage=data.get("usage"),
                                cost=_extract_cost(data),
                            )

                        text = await response.text()
                        retry_after = response.headers.get("Retry-After")
                        if response.status == 404 and "No endpoints found for" in text:
                            raise OpenRouterModelUnavailable(model, text)
                        if response.status == 400 and "maximum context length" in text:
                            new_max_tokens = _context_limited_max_tokens(text, current_max_tokens)
                            if new_max_tokens == 0:
                                raise RuntimeError(f"Prompt exceeds context limit for {model}: {text}")
                            if (
                                new_max_tokens is not None
                                and new_max_tokens < current_max_tokens
                                and attempt < max_retries
                            ):
                                print(
                                    f"Reducing max_tokens for {model} from {current_max_tokens} to {new_max_tokens} "
                                    "due to context limit."
                                )
                                current_max_tokens = new_max_tokens
                                attempt += 1
                                continue
                        if response.status in {429, 500, 502, 503, 504} and attempt < max_retries:
                            delay = _retry_delay(attempt, retry_after)
                            await asyncio.sleep(delay)
                            attempt += 1
                            continue

                        raise RuntimeError(f"API request failed ({response.status}): {text}")
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            if attempt < max_retries:
                delay = _retry_delay(attempt, None)
                await asyncio.sleep(delay)
                attempt += 1
                continue
            raise RuntimeError(f"API request failed: {exc}") from exc


async def call_openrouter_with_prefill(
    messages: list[dict[str, str]],
    model: str,
    temperature: float | None = None,
    max_tokens: int = 100000,
    max_continuations: int = 3,
    extra_body: dict[str, Any] | None = None,
) -> LLMResponse:
    """Call OpenRouter with automatic prefill continuation for long responses.

    If the model hits the length limit, this function will automatically
    continue the generation by prefilling the assistant message.

    Args:
        messages: List of message dicts (must have assistant prefill as last message)
        model: Model identifier
        temperature: Sampling temperature (omit to use provider default)
        max_tokens: Maximum tokens to generate
        max_continuations: Maximum number of continuation attempts

    Returns:
        LLMResponse with combined answer and reasoning
    """
    continuations = 0
    usage_total: dict[str, Any] | None = None
    cost_total = 0.0
    saw_cost = False

    while True:
        result = await call_openrouter(
            messages,
            model,
            temperature,
            max_tokens,
            include_reasoning=True,
            extra_body=extra_body,
        )
        usage_total = _merge_usage(usage_total, result.usage)
        if result.cost is not None:
            cost_total += result.cost
            saw_cost = True

        if result.finish_reason != "length" or continuations >= max_continuations:
            break

        # Prefill continuation
        continuations += 1
        print(f"Prefilled response for {model} with {continuations} responses")

        if result.reasoning and result.answer:
            messages[-1]["content"] += f"{result.reasoning}</think>{result.answer}"
        elif result.reasoning:
            messages[-1]["content"] += result.reasoning
        elif result.answer:
            messages[-1]["content"] += result.answer
        else:
            raise RuntimeError("No response from model to continue")

    # Combine prefilled content with final response
    if continuations > 0 and result.reasoning:
        result = LLMResponse(
            answer=result.answer,
            reasoning=messages[-1]["content"] + result.reasoning,
            finish_reason=result.finish_reason,
            usage=usage_total,
            cost=cost_total if saw_cost else result.cost,
        )

    # Clean up response
    answer = result.answer.strip() if result.answer else None
    reasoning = result.reasoning.strip() if result.reasoning else None

    # Ensure reasoning starts with <think>
    if reasoning and not reasoning.startswith("<think>"):
        reasoning = "<think>" + reasoning

    # Extract reasoning from answer if embedded and not already extracted
    if not reasoning and answer and "</think>" in answer:
        think_start = answer.rfind("<think>") + len("<think>")
        think_end = answer.rfind("</think>")
        if think_start > 0 and think_end > think_start:
            reasoning = answer[think_start:think_end].strip()
            answer = (answer[: think_start - len("<think>")] + answer[think_end + len("</think>") :]).strip()
    elif not answer and reasoning and reasoning.endswith("</think>"):
        think_end = reasoning.rfind("</think>")
        if think_end > 0:
            answer = reasoning[think_end + len("</think>"):].strip()
            reasoning = reasoning[:think_end].strip() + "</think>"

    return LLMResponse(
        answer=answer,
        reasoning=reasoning,
        finish_reason=result.finish_reason,
        usage=usage_total,
        cost=cost_total if saw_cost else result.cost,
    )
