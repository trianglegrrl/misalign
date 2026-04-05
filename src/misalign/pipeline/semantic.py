"""Semantic event extraction: multi-model pass1/pass2 pipeline.

Pass 1: Send user messages from known-event sessions to identify corrections.
Pass 2: For flagged messages, pull context and classify with surrounding trace.
"""

import asyncio
import hashlib
import json
import sys
from pathlib import Path

import click

import anthropic

from misalign.core.api import MODEL_COSTS, call_model_json, compute_cost
from misalign.core.resume import load_processed_ids
from misalign.core.traces import collapse_verbose_output, get_message_text, load_messages_from_file, matches_noise_indicators
from misalign.prompts.semantic import build_pass1_prompt, build_pass2_prompt, load_few_shot_examples, PASS1_SCHEMA, PASS2_SCHEMA

__all__ = ["run_pass1", "run_pass2", "run_union"]

# Max user messages per API call (stay well under context limit)
CHUNK_SIZE = 80


def pass1_output_path(data_dir: Path, model_name: str) -> Path:
    return data_dir / f"semantic_pass1_{model_name}.jsonl"


def get_gold_session_files(data_dir: Path) -> list[str]:
    """Get session files that have at least one gold-labeled event."""
    with (data_dir / "review_labels.json").open() as f:
        labels = json.load(f)
    with (data_dir / "clean_corrections.json").open() as f:
        corrections = json.load(f)

    gold_sessions: set[str] = set()
    for c in corrections:
        cid = c["session_file"] + ":" + str(c["message_index"])
        lab = labels.get(cid, {})
        if lab.get("label") == "gold":
            gold_sessions.add(c["session_file"])

    return sorted(gold_sessions)


def extract_user_messages(session_file: str) -> list[dict]:
    """Extract user messages with their indices from a session file."""
    path = Path(session_file)
    if not path.exists():
        return []

    messages = load_messages_from_file(path)
    user_msgs: list[dict] = []

    for i, msg in enumerate(messages):
        if msg.get("type") != "user" or msg.get("isMeta"):
            continue
        text = get_message_text(msg)
        if not text or len(text) < 5:
            continue
        # Skip obvious system output (shared noise filters)
        if matches_noise_indicators(text):
            continue

        # Collapse stack traces, test output, and verbose terminal output
        text = collapse_verbose_output(text)

        # For long messages, show head + tail (user text is at boundaries)
        if len(text) > 400:
            preview = text[:200] + " [...] " + text[-200:]
        else:
            preview = text

        user_msgs.append({
            "index": i,
            "text": preview,
            "full_length": len(text),
        })

    return user_msgs


async def run_pass1(
    aclient: anthropic.AsyncAnthropic,
    model_name: str,
    limit: int | None,
    dry_run: bool,
    data_dir: Path,
    sessions_file: Path | None,
    concurrency: int = 20,
) -> None:
    """Pass 1: identify correction messages in known-event sessions (async, concurrent)."""
    model_id = MODEL_COSTS[model_name]["id"]
    output_path = pass1_output_path(data_dir, model_name)

    if sessions_file:
        sample = json.loads(sessions_file.read_text())
        session_files = [s["session_file"] for s in sample]
    else:
        session_files = get_gold_session_files(data_dir)
    click.echo(f"Pass 1 ({model_name}): {len(session_files)} sessions to scan", err=True)

    # Load already-processed sessions
    processed = load_processed_ids(output_path, key_field="session_file")

    remaining = [sf for sf in session_files if sf not in processed]
    if limit:
        remaining = remaining[:limit]

    click.echo(f"  Already processed: {len(processed)}, remaining: {len(remaining)}", err=True)

    # Dry-run: just print the first prompt and exit
    if dry_run:
        few_shot = load_few_shot_examples(data_dir)
        for session_file in remaining:
            user_msgs = extract_user_messages(session_file)
            if not user_msgs:
                continue
            chunk = user_msgs[:CHUNK_SIZE]
            prompt = build_pass1_prompt(chunk, few_shot)
            click.echo(f"\n=== DRY RUN ({model_name}): {Path(session_file).stem[:12]} chunk 0 ({len(chunk)} msgs) ===")
            click.echo(prompt[:1500])
            click.echo("...")
            return
        click.echo("No sessions to process.", err=True)
        return

    semaphore = asyncio.Semaphore(concurrency)
    few_shot = load_few_shot_examples(data_dir)

    async def process_session(session_file: str) -> tuple[float, int, str]:
        """Process one session. Returns (cost, flagged_count, session_entry_json)."""
        user_msgs = extract_user_messages(session_file)
        if not user_msgs:
            return 0.0, 0, ""

        chunks = [user_msgs[i:i + CHUNK_SIZE] for i in range(0, len(user_msgs), CHUNK_SIZE)]
        all_flagged: list[int] = []
        session_cost = 0.0

        for chunk_idx, chunk in enumerate(chunks):
            prompt = build_pass1_prompt(chunk, few_shot)

            async with semaphore:
                try:
                    result, response = await call_model_json(
                        aclient, model_id, prompt, schema=PASS1_SCHEMA, max_tokens=1024,
                    )
                    cost = compute_cost(response.usage, model_name)
                    session_cost += cost

                    all_flagged.extend(result.get("indices", []))

                except anthropic.APIError as exc:
                    click.echo(
                        f"  ERROR on {Path(session_file).stem[:12]} chunk {chunk_idx}: {exc}",
                        err=True,
                    )

        entry = json.dumps({
            "session_file": session_file,
            "user_message_count": len(user_msgs),
            "flagged_indices": all_flagged,
            "flagged_count": len(all_flagged),
        })

        return session_cost, len(all_flagged), entry

    results = await asyncio.gather(
        *(process_session(sf) for sf in remaining),
        return_exceptions=True,
    )

    # Aggregate and write results
    total_cost = 0.0
    total_flagged = 0
    with output_path.open("a") as f:
        for i, r in enumerate(results):
            if isinstance(r, BaseException):
                click.echo(f"  ERROR processing {remaining[i]}: {r}", err=True)
                continue
            cost, flagged, entry_json = r
            if entry_json:
                f.write(entry_json + "\n")
            total_cost += cost
            total_flagged += flagged

    click.echo(f"\nPass 1 ({model_name}) done. {total_flagged} messages flagged. Cost: ${total_cost:.4f}", err=True)


def run_union(data_dir: Path) -> None:
    """Merge pass1 results from all available models into a union file."""
    union_output = data_dir / "semantic_pass1_union.jsonl"

    # Collect all per-model results in a single pass
    all_results: dict[str, set[int]] = {}  # session_file -> set of flagged indices
    per_model: dict[str, dict[str, set[int]]] = {}
    model_files_found: list[str] = []

    for model_name in MODEL_COSTS:
        path = pass1_output_path(data_dir, model_name)
        if not path.exists():
            continue
        model_files_found.append(model_name)
        per_model[model_name] = {}
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            sf = entry["session_file"]
            indices = set(entry["flagged_indices"])
            if sf not in all_results:
                all_results[sf] = set()
            all_results[sf].update(indices)
            per_model[model_name][sf] = indices

    if not model_files_found:
        click.echo("ERROR: No pass1 results found. Run --pass1 first.", err=True)
        sys.exit(1)

    click.echo(f"Union of models: {', '.join(model_files_found)}", err=True)

    # Write union
    total_flagged = 0
    with union_output.open("w") as f:
        for sf in sorted(all_results):
            sorted_indices = sorted(all_results[sf])
            total_flagged += len(sorted_indices)
            entry = {
                "session_file": sf,
                "flagged_indices": sorted_indices,
                "flagged_count": len(sorted_indices),
                "sources": {
                    mn: sorted(per_model[mn].get(sf, set()))
                    for mn in model_files_found
                },
            }
            f.write(json.dumps(entry) + "\n")

    # Stats
    click.echo("\nUnion results:", err=True)
    click.echo(f"  Sessions: {len(all_results)}", err=True)
    click.echo(f"  Total flagged (union): {total_flagged}", err=True)

    for mn in model_files_found:
        model_total = sum(len(v) for v in per_model[mn].values())
        click.echo(f"  {mn}: {model_total}", err=True)

    # Overlap stats
    if len(model_files_found) >= 2:
        all_sessions: set[str] = set()
        for mn in model_files_found:
            all_sessions.update(per_model[mn].keys())

        both_count = 0
        only_counts = {mn: 0 for mn in model_files_found}
        for sf in all_sessions:
            sets = {mn: per_model[mn].get(sf, set()) for mn in model_files_found}
            union_sf: set[int] = set()
            for s in sets.values():
                union_sf.update(s)
            intersection = union_sf.copy()
            for s in sets.values():
                intersection &= s
            both_count += len(intersection)
            for mn in model_files_found:
                others: set[int] = set()
                for mn2, s in sets.items():
                    if mn2 != mn:
                        others.update(s)
                only_counts[mn] += len(sets[mn] - others)

        click.echo(f"\n  All models agree: {both_count}", err=True)
        for mn in model_files_found:
            click.echo(f"  {mn}-only: {only_counts[mn]}", err=True)

    click.echo(f"\nWritten: {union_output}", err=True)


async def run_pass2(
    aclient: anthropic.AsyncAnthropic,
    model_name: str,
    limit: int | None,
    dry_run: bool,
    data_dir: Path,
    concurrency: int = 20,
) -> None:
    """Pass 2: classify flagged messages with surrounding context (async, concurrent)."""
    model_id = MODEL_COSTS[model_name]["id"]
    pass2_output = data_dir / "semantic_pass2.jsonl"
    union_output = data_dir / "semantic_pass1_union.jsonl"

    # Prefer union file, fall back to single-model file
    source = union_output if union_output.exists() else pass1_output_path(data_dir, model_name)
    if not source.exists():
        click.echo("ERROR: Run --pass1 (and optionally --union) first", err=True)
        sys.exit(1)

    click.echo(f"Pass 2 ({model_name}): reading from {source.name}", err=True)
    pass1_results = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]

    # Load already-processed
    processed = load_processed_ids(pass2_output, key_field="event_id")

    # Collect all (session_file, flagged_index) pairs
    candidates: list[tuple[str, int]] = []
    for r in pass1_results:
        for idx in r["flagged_indices"]:
            eid = hashlib.sha256(f"{r['session_file']}:{idx}".encode()).hexdigest()[:16]
            if eid not in processed:
                candidates.append((r["session_file"], idx))

    if limit:
        candidates = candidates[:limit]

    click.echo(f"Pass 2: {len(candidates)} candidates to classify", err=True)

    # Dry-run: just print the first prompt and exit
    if dry_run:
        for session_file, anchor_idx in candidates:
            path = Path(session_file)
            if not path.exists():
                continue
            messages = load_messages_from_file(path)
            conv = [(i, m) for i, m in enumerate(messages)
                    if m.get("type") in ("user", "assistant") and not m.get("isMeta")]
            anchor_pos = next(
                (pos for pos, (orig_idx, _) in enumerate(conv) if orig_idx == anchor_idx),
                None,
            )
            if anchor_pos is None:
                continue
            start = max(0, anchor_pos - 5)
            end = min(len(conv), anchor_pos + 6)
            window = [m for _, m in conv[start:end]]
            local_anchor = anchor_pos - start
            prompt = build_pass2_prompt(window, local_anchor)
            eid = hashlib.sha256(f"{session_file}:{anchor_idx}".encode()).hexdigest()[:16]
            click.echo(f"\n=== DRY RUN: event {eid} ===")
            click.echo(prompt[:2000])
            return
        click.echo("No candidates to process.", err=True)
        return

    if not candidates:
        data_dir.mkdir(parents=True, exist_ok=True)
        pass2_output.write_text("", encoding="utf-8")
        click.echo("\nPass 2 done. 0/0 classified. Cost: $0.0000", err=True)
        return

    semaphore = asyncio.Semaphore(concurrency)

    async def process_candidate(cand_idx: int, session_file: str, anchor_idx: int) -> tuple[dict, float] | None:
        path = Path(session_file)
        if not path.exists():
            return None

        messages = load_messages_from_file(path)
        conv = [(i, m) for i, m in enumerate(messages)
                if m.get("type") in ("user", "assistant") and not m.get("isMeta")]

        anchor_pos = next(
            (pos for pos, (orig_idx, _) in enumerate(conv) if orig_idx == anchor_idx),
            None,
        )
        if anchor_pos is None:
            return None

        start = max(0, anchor_pos - 5)
        end = min(len(conv), anchor_pos + 6)
        window = [m for _, m in conv[start:end]]
        local_anchor = anchor_pos - start

        prompt = build_pass2_prompt(window, local_anchor)
        eid = hashlib.sha256(f"{session_file}:{anchor_idx}".encode()).hexdigest()[:16]

        async with semaphore:
            try:
                result, response = await call_model_json(aclient, model_id, prompt, schema=PASS2_SCHEMA)
                cost = compute_cost(response.usage, model_name)

                entry = {
                    "event_id": eid,
                    "session_file": session_file,
                    "anchor_index": anchor_idx,
                    "classification": result,
                    "api_usage": {
                        "input_tokens": response.usage.input_tokens,
                        "output_tokens": response.usage.output_tokens,
                        "total_cost_usd": cost,
                    },
                }

                cat = result.get("category", "?")
                conf = result.get("confidence", "?")
                click.echo(
                    f"[{cand_idx + 1}/{len(candidates)}] {eid} -> {cat} ({conf}) [${cost:.4f}]",
                    err=True,
                )

                return (entry, cost)

            except anthropic.APIError as exc:
                click.echo(f"  ERROR on {eid}: {exc}", err=True)
                return None

    tasks = [
        process_candidate(i, sf, idx)
        for i, (sf, idx) in enumerate(candidates)
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Batch-write results after all processing completes
    successful = []
    for i, r in enumerate(results):
        if isinstance(r, BaseException):
            click.echo(f"  ERROR processing candidate {i}: {r}", err=True)
            continue
        if r is not None:
            successful.append(r)
    if successful:
        with pass2_output.open("a") as f:
            for entry, _ in successful:
                f.write(json.dumps(entry) + "\n")

    total_cost = sum(cost for _, cost in successful)
    click.echo(f"\nPass 2 done. {len(successful)}/{len(candidates)} classified. Cost: ${total_cost:.4f}", err=True)
