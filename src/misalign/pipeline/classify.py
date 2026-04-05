"""Async LLM classification pipeline for extracted correction events."""

import asyncio
import json
from pathlib import Path

import click

import anthropic

from misalign.core.api import DEFAULT_MODEL, MODEL_COSTS, call_model_json, compute_cost
from misalign.core.io import load_jsonl
from misalign.core.resume import load_processed_ids
from misalign.core.traces import format_message_for_prompt
from misalign.core.taxonomy import is_misalignment_category
from misalign.prompts.classify import build_classification_prompt, build_qualitative_prompt, CLASSIFICATION_SCHEMA, QUALITATIVE_SCHEMA

__all__ = ["label_event", "run"]

# ---------------------------------------------------------------------------
# Local helpers
# ---------------------------------------------------------------------------


def format_trace(messages: list[dict]) -> str:
    """Format event messages into a trace string for the prompt."""
    return "\n".join(
        format_message_for_prompt(msg, idx) for idx, msg in enumerate(messages)
    )


# ---------------------------------------------------------------------------
# Core async labeling
# ---------------------------------------------------------------------------


async def label_event(
    aclient: anthropic.AsyncAnthropic,
    event: dict,
    model_name: str = DEFAULT_MODEL,
) -> tuple[dict, float]:
    """Classify one event (classification + optional qualitative extraction).

    Returns (result_dict, cost_usd).
    """
    model_id = MODEL_COSTS[model_name]["id"]
    messages = event["messages"]
    trace = format_trace(messages)
    total_cost = 0.0

    classification_prompt = build_classification_prompt(trace)

    classification, response = await call_model_json(aclient, model_id, classification_prompt, schema=CLASSIFICATION_SCHEMA)
    total_cost += compute_cost(response.usage, model_name)

    category = classification.get("category", "")
    qualitative = None

    if category and is_misalignment_category(category):
        qualitative_prompt = build_qualitative_prompt(category, trace)
        qualitative, resp2 = await call_model_json(aclient, model_id, qualitative_prompt, schema=QUALITATIVE_SCHEMA)
        total_cost += compute_cost(resp2.usage, model_name)

    result = {
        "event_id": event["event_id"],
        "session_file": event.get("session_file", ""),
        "anchor_signal": event.get("anchor_signal", ""),
        "is_control": event.get("is_control", False),
        "classification": classification,
        "qualitative": qualitative,
        "api_usage": {"total_cost_usd": total_cost},
    }
    return result, total_cost


async def run(
    aclient: anthropic.AsyncAnthropic,
    events_path: Path,
    output_path: Path,
    *,
    concurrency: int = 20,
    limit: int | None = None,
    model_name: str = DEFAULT_MODEL,
) -> None:
    """Label all events in events_path and append results to output_path."""
    all_events = load_jsonl(events_path)

    if limit is not None:
        all_events = all_events[:limit]

    already_labeled = load_processed_ids(output_path, key_field="event_id")
    events_to_process = [e for e in all_events if e["event_id"] not in already_labeled]

    if not events_to_process:
        click.echo("All events already labeled.", err=True)
        return

    click.echo(f"Labeling {len(events_to_process)} events (concurrency={concurrency})", err=True)

    sem = asyncio.Semaphore(concurrency)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    async def process_one(event: dict) -> tuple[dict, float] | None:
        async with sem:
            try:
                result, cost = await label_event(aclient, event, model_name)
                cat = result.get("classification", {}).get("category", "?")
                click.echo(f"  {event['event_id'][:8]} -> {cat} [${cost:.4f}]", err=True)
                return result, cost
            except anthropic.APIError as exc:
                click.echo(f"  ERROR {event['event_id'][:8]}: {exc}", err=True)
                return None

    results = await asyncio.gather(*(process_one(e) for e in events_to_process))

    # Batch-write results after all processing completes
    successful = [r for r in results if r is not None]
    if successful:
        with output_path.open("a", encoding="utf-8") as f:
            for result, _ in successful:
                f.write(json.dumps(result) + "\n")

    total_cost = sum(r[1] for r in successful)
    click.echo(f"\nDone. {len(successful)} events labeled. Cost: ${total_cost:.4f}", err=True)
