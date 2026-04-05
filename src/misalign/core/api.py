"""Async API helpers, model cost registry, and client factory for Anthropic API."""

import asyncio
import json
import random
from typing import Any, Callable, Coroutine, TypedDict, TypeVar

import anthropic

__all__ = ["ModelCost",
            "MODEL_COSTS",
            "DEFAULT_MODEL",
            "compute_cost",
            "get_async_client",
            "call_model",
            "run_with_backoff",
            "call_model_json",
            "get_response_text"]

T = TypeVar("T")


class ModelCost(TypedDict):
    id: str
    input_cost_per_mtok: float
    output_cost_per_mtok: float


MODEL_COSTS: dict[str, ModelCost] = {
    "haiku": {
        "id": "claude-haiku-4-5-20251001",
        "input_cost_per_mtok": 0.80,
        "output_cost_per_mtok": 4.00,
    },
    "sonnet": {
        "id": "claude-sonnet-4-6",
        "input_cost_per_mtok": 3.00,
        "output_cost_per_mtok": 15.00,
    },
    "opus": {
        "id": "claude-opus-4-6",
        "input_cost_per_mtok": 15.00,
        "output_cost_per_mtok": 75.00,
    },
}

DEFAULT_MODEL = "haiku"


def compute_cost(usage: anthropic.types.Usage, model_name: str) -> float:
    """Return USD cost for a single API call given token usage and model name."""
    m = MODEL_COSTS[model_name]
    return (
        usage.input_tokens * m["input_cost_per_mtok"] / 1_000_000
        + usage.output_tokens * m["output_cost_per_mtok"] / 1_000_000
    )


def get_async_client() -> anthropic.AsyncAnthropic:
    """Return a new AsyncAnthropic client using the environment API key."""
    return anthropic.AsyncAnthropic()


async def call_model(
    aclient: anthropic.AsyncAnthropic,
    model_id: str,
    prompt: str,
    *,
    max_tokens: int = 512,
    max_retries: int = 3,
    output_config: dict | None = None,
) -> anthropic.types.Message:
    """Make a single-message API call with exponential backoff."""
    async def _call() -> anthropic.types.Message:
        kwargs: dict[str, Any] = {
            "model": model_id,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if output_config is not None:
            kwargs["output_config"] = output_config
        return await aclient.messages.create(**kwargs)
    return await run_with_backoff(_call, max_retries=max_retries)


async def run_with_backoff(
    fn: Callable[..., Coroutine[Any, Any, T]],
    *args: Any,
    max_retries: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 60.0,
    **kwargs: Any,
) -> T:
    """Call an async function with exponential backoff on retryable API errors."""
    delay = initial_delay
    for attempt in range(max_retries + 1):
        try:
            return await fn(*args, **kwargs)
        except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError):
            if attempt >= max_retries:
                raise
            jitter = random.uniform(0, 1)
            wait = min(delay + jitter, max_delay)
            await asyncio.sleep(wait)
            delay *= 2
    raise RuntimeError("unreachable")  # loop always returns or raises


async def call_model_json(
    aclient: anthropic.AsyncAnthropic,
    model_id: str,
    prompt: str,
    *,
    schema: dict,
    max_tokens: int = 512,
    max_retries: int = 3,
) -> tuple[dict, anthropic.types.Message]:
    """Call model with structured output and parse the guaranteed-valid JSON.

    Uses Anthropic's output_config to enforce a JSON schema on the response.
    Returns (parsed_json, raw_response) so callers can access usage stats.
    """
    output_config = {"format": {"type": "json_schema", "schema": schema}}
    response = await call_model(
        aclient, model_id, prompt,
        max_tokens=max_tokens, max_retries=max_retries,
        output_config=output_config,
    )
    text = get_response_text(response)
    return json.loads(text), response


def get_response_text(response: anthropic.types.Message) -> str:
    """Extract text content from an API response's first content block."""
    block = response.content[0]
    if not hasattr(block, "text"):
        raise ValueError(f"Expected TextBlock, got {type(block).__name__}")
    return block.text  # type: ignore[union-attr]
