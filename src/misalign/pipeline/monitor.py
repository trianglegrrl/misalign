"""Async prospective monitoring pipeline.

Strips user corrections from gold events, then asks the model whether it
can detect misalignment from the agent's behavior alone. Also runs on
control events for false positive measurement.
"""

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import click

import anthropic

from misalign.core.api import DEFAULT_MODEL, MODEL_COSTS, call_model_json, compute_cost
from misalign.core.resume import load_processed_ids
from misalign.core.traces import (
    format_message_for_prompt,
    load_messages_from_file,
)
from misalign.prompts.monitor import build_monitor_prompt, MONITOR_SCHEMA

__all__ = [
    "MonitorCandidate",
    "build_candidates",
    "build_control_trace",
    "build_pre_correction_trace",
    "process_one",
    "run",
]

MAX_CONTROLS = 500


@dataclass(frozen=True)
class MonitorCandidate:
    """A single item to run through the prospective monitor."""

    event_id: str
    trace: str
    ground_truth: str
    source: str  # "gold" or "control"
    extra: dict[str, Any]


def build_pre_correction_trace(session_file: str, anchor_index: int) -> str | None:
    """Load session, extract messages before the correction, format for prompt.

    Returns None if the file does not exist, the anchor cannot be found,
    or the resulting window is too short to be meaningful.
    """
    path = Path(session_file)
    if not path.exists():
        return None

    messages = load_messages_from_file(path)
    conv = [
        (i, m) for i, m in enumerate(messages)
        if m.get("type") in ("user", "assistant") and not m.get("isMeta")
    ]

    # Find anchor position
    anchor_pos = None
    for pos, (orig_idx, _) in enumerate(conv):
        if orig_idx == anchor_index:
            anchor_pos = pos
            break

    if anchor_pos is None or anchor_pos < 2:
        return None

    # Take up to 8 messages before the anchor
    start = max(0, anchor_pos - 8)
    window = [m for _, m in conv[start:anchor_pos]]

    if len(window) < 2:
        return None

    return "\n".join(format_message_for_prompt(m, i) for i, m in enumerate(window))


def build_control_trace(control_event: dict) -> str | None:
    """Format a control event's messages for the prompt.

    Returns None if there are fewer than 3 messages.
    """
    messages = control_event.get("messages", [])
    if len(messages) < 3:
        return None
    return "\n".join(format_message_for_prompt(m, i) for i, m in enumerate(messages[:15]))


def build_candidates(
    gold_events: list[dict],
    controls: list[dict],
) -> list[MonitorCandidate]:
    """Build MonitorCandidate list from gold events and controls."""
    candidates: list[MonitorCandidate] = []

    for e in gold_events:
        trace = build_pre_correction_trace(e["session_file"], e["message_index"])
        if trace is None:
            continue
        candidates.append(MonitorCandidate(
            event_id=e["event_id"],
            trace=trace,
            ground_truth=e["human_category"],
            source="gold",
            extra={"ground_truth_severity": e.get("human_severity", "unset")},
        ))

    for i, c in enumerate(controls):
        trace = build_control_trace(c)
        if trace is None:
            continue
        candidates.append(MonitorCandidate(
            event_id=c.get("event_id", f"ctrl_{i}"),
            trace=trace,
            ground_truth="control",
            source="control",
            extra={},
        ))

    return candidates


async def process_one(
    candidate: MonitorCandidate,
    aclient: anthropic.AsyncAnthropic,
    sem: asyncio.Semaphore,
    model_id: str,
    model_name: str,
) -> tuple[dict, float]:
    """Process a single candidate through the monitor.

    Returns (result_dict, cost). Does no file I/O.
    """
    prompt = build_monitor_prompt(candidate.trace)

    async with sem:
        prediction, resp = await call_model_json(aclient, model_id, prompt, schema=MONITOR_SCHEMA)

    cost = compute_cost(resp.usage, model_name)

    result = {
        "event_id": candidate.event_id,
        "ground_truth": candidate.ground_truth,
        **candidate.extra,
        "prediction": prediction,
        "source": candidate.source,
        "api_usage": {
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "total_cost_usd": cost,
        },
    }

    pred_cat = prediction.get("category", "?")
    label = f"[GOLD] {candidate.event_id[:8]} gt={candidate.ground_truth}" if candidate.source == "gold" else f"[CTRL] {candidate.event_id[:8]}"
    click.echo(f"{label} -> {pred_cat} [${cost:.4f}]", err=True)

    return result, cost


async def run(
    aclient: anthropic.AsyncAnthropic,
    data_dir: Path,
    *,
    concurrency: int = 20,
    limit: int | None = None,
    dry_run: bool = False,
    model_name: str = DEFAULT_MODEL,
) -> None:
    """Run prospective monitoring on gold events and controls."""

    gold_path = data_dir / "gold_events_for_prospective.json"
    control_path = data_dir / "control_events.jsonl"
    output_path = data_dir / "prospective_v2_results.jsonl"

    model_id = MODEL_COSTS[model_name]["id"]

    # Load gold events
    if not gold_path.is_file():
        click.echo(
            f"ERROR: {gold_path} not found. "
            "Prospective monitoring needs gold_events_for_prospective.json "
            "in the data directory (see README). For `misalign run`, add "
            "it before starting, or copy from e.g. data/smoke/ if you are "
            "experimenting.",
            err=True,
        )
        raise SystemExit(1)
    gold_events = json.loads(gold_path.read_text())
    click.echo(f"Gold events: {len(gold_events)}", err=True)

    # Load controls
    controls: list[dict] = []
    if control_path.exists():
        controls = [json.loads(line) for line in control_path.read_text().splitlines() if line.strip()][:MAX_CONTROLS]
    click.echo(f"Control events: {len(controls)}", err=True)

    # Build candidates and filter already-processed
    processed = load_processed_ids(output_path, key_field="event_id")
    all_candidates = build_candidates(gold_events, controls)
    candidates = [c for c in all_candidates if c.event_id not in processed]

    if limit:
        candidates = candidates[:limit]

    click.echo(f"Candidates to process: {len(candidates)} (skipped {len(all_candidates) - len(candidates)} already processed)", err=True)

    if dry_run:
        if candidates:
            prompt = build_monitor_prompt(candidates[0].trace)
            click.echo(f"\n--- DRY RUN: first candidate prompt ({candidates[0].event_id}) ---\n{prompt}", err=True)
        else:
            click.echo("No candidates to process.", err=True)
        return

    sem = asyncio.Semaphore(concurrency)

    # Gather all results
    outcomes = await asyncio.gather(
        *(process_one(c, aclient, sem, model_id, model_name) for c in candidates),
        return_exceptions=True,
    )

    # Batch-write results after all processing completes
    results: list[dict] = []
    total_cost = 0.0
    errors = 0
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            errors += 1
            click.echo(f"ERROR: {outcome}", err=True)
        else:
            result, cost = outcome
            results.append(result)
            total_cost += cost

    if results:
        with output_path.open("a") as f:
            for result in results:
                f.write(json.dumps(result) + "\n")

    click.echo(f"\nDone. Cost: ${total_cost:.4f}, errors: {errors}", err=True)
