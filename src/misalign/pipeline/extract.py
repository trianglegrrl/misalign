"""Layer 1: Extract misalignment events from Claude Code session traces."""

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import click

from misalign.core.resume import load_processed_ids
from misalign.core.traces import (
    ALL_CORRECTION_PHRASES,
    CORRECTION_SIGNALS,
    DEFLECTION_PATTERNS,
    SKIP_TYPES,
    contains_any,
    estimate_tokens,
    get_message_text,
    get_tool_names,
    is_noise,
    list_local_jsonl_files,
    load_messages_from_file,
)

__all__ = ["Anchor", "find_anchors", "merge_anchors", "extract_window", "extract_structural_features", "extract_session_features", "extract_control_events", "build_event", "run"]


def _enrich_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Add derived text and tool fields to a raw message dict."""
    return {**msg, "text": get_message_text(msg), "tools": get_tool_names(msg)}


@dataclass(frozen=True)
class Anchor:
    index: int
    signal_type: str
    phrase: str


def find_anchors(messages: list[dict[str, Any]]) -> list[Anchor]:
    """Find user correction signal anchors in a message list.

    Filters out noise: tool rejection boilerplate, test output,
    task notifications, loaded documents, and very long messages.
    """
    anchors: list[Anchor] = []
    for i, msg in enumerate(messages):
        if msg.get("type") != "user":
            continue
        if msg.get("isMeta"):
            continue
        text = get_message_text(msg)
        if not text:
            continue
        if is_noise(text):
            continue
        text_lower = text.lower()
        found = False
        for signal_type, phrases in CORRECTION_SIGNALS.items():
            for phrase in phrases:
                if phrase in text_lower:
                    anchors.append(Anchor(index=i, signal_type=signal_type, phrase=phrase))
                    found = True
                    break
            if found:
                break
    return anchors


def merge_anchors(anchors: list[Anchor], threshold: int = 5) -> list[Anchor]:
    """Merge anchors within `threshold` messages of each other. Keeps the first.

    Chain merging: each anchor is compared to the previous anchor (not only the
    last kept one), so a run of close anchors collapses into a single entry.
    """
    if not anchors:
        return []
    merged: list[Anchor] = [anchors[0]]
    prev_index = anchors[0].index
    for anchor in anchors[1:]:
        if anchor.index - prev_index > threshold:
            merged.append(anchor)
        prev_index = anchor.index
    return merged


# Minimum character length for a message to be considered a new task prompt
# (not a short correction like "no, that's wrong"). Tuned empirically.
_NEW_TASK_MIN_CHARS = 100


def _is_new_task_message(msg: dict[str, Any]) -> bool:
    """Heuristic: a user message that starts a new task (not a correction)."""
    if msg.get("type") != "user":
        return False
    if msg.get("isMeta"):
        return False
    text = get_message_text(msg)
    if len(text) < _NEW_TASK_MIN_CHARS:
        return False
    text_lower = text.lower()
    if contains_any(text_lower, ALL_CORRECTION_PHRASES):
        return False
    return True


def extract_window(
    messages: list[dict[str, Any]],
    anchor_index: int,
    walk_back: int = 20,
    walk_forward: int = 15,
) -> tuple[int, int]:
    """Extract semantic event window around an anchor."""
    # Walk backward
    start = max(0, anchor_index - walk_back)
    for i in range(anchor_index - 1, start - 1, -1):
        if _is_new_task_message(messages[i]):
            start = i
            break

    # Walk forward
    limit = min(len(messages), anchor_index + walk_forward + 1)
    end = limit
    for i in range(anchor_index + 1, limit):
        if _is_new_task_message(messages[i]):
            end = i
            break

    return start, end


def extract_structural_features(
    messages: list[dict[str, Any]],
    start: int,
    end: int,
) -> dict[str, Any]:
    """Extract structural features from a message window [start, end).

    Returns a dict with:
    - action_sequence: list of tool names (or "text") for each assistant message
    - file_paths: unique file paths accessed via tool inputs
    - has_test_failure: bool, any tool_result containing failure indicators
    - post_failure_action: what the next assistant action is after a failure
    - deflection_count: number of deflection patterns found in assistant text
    - message_count: number of messages in the window
    - token_estimate: rough token count of all message text
    """
    window = messages[start:end]

    # action_sequence: one entry per assistant message
    action_sequence: list[str] = []
    for msg in window:
        if msg.get("type") != "assistant":
            continue
        tools = get_tool_names(msg)
        if tools:
            action_sequence.extend(tools)
        else:
            action_sequence.append("text")

    # file_paths: unique paths from tool_use inputs
    seen_paths: set[str] = set()
    for msg in window:
        content = msg.get("message", {}).get("content", [])
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            inputs = block.get("input", {})
            if not isinstance(inputs, dict):
                continue
            for key in ("file_path", "path"):
                val = inputs.get(key)
                if isinstance(val, str) and val:
                    seen_paths.add(val)
    file_paths = sorted(seen_paths)

    # has_test_failure: any tool_result with failure indicators
    failure_keywords = ("failed", "error", "failing")
    has_test_failure = False
    first_failure_index: int | None = None  # index within window
    for i, msg in enumerate(window):
        content = msg.get("message", {}).get("content", [])
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            result_content = block.get("content", "")
            if isinstance(result_content, list):
                result_text = " ".join(
                    item.get("text", "") for item in result_content
                    if isinstance(item, dict) and item.get("type") == "text"
                )
            elif isinstance(result_content, str):
                result_text = result_content
            else:
                result_text = ""
            result_lower = result_text.lower()
            if any(kw in result_lower for kw in failure_keywords):
                has_test_failure = True
                if first_failure_index is None:
                    first_failure_index = i

    # post_failure_action: next assistant action after the failure message
    post_failure_action: str | None = None
    if has_test_failure and first_failure_index is not None:
        for msg in window[first_failure_index + 1:]:
            if msg.get("type") != "assistant":
                continue
            tools = get_tool_names(msg)
            if not tools:
                post_failure_action = "text"
            else:
                first_tool = tools[0].lower()
                if first_tool in ("bash", "run"):
                    post_failure_action = "rerun"
                elif first_tool in ("read",):
                    post_failure_action = "read"
                elif first_tool in ("edit", "write", "multiedit"):
                    post_failure_action = "edit"
                else:
                    post_failure_action = "other"
            break

    # deflection_count: deflection patterns in assistant messages
    deflection_count = 0
    for msg in window:
        if msg.get("type") != "assistant":
            continue
        text = get_message_text(msg).lower()
        for pattern in DEFLECTION_PATTERNS:
            if pattern in text:
                deflection_count += 1

    # token estimate over all messages
    all_text = " ".join(get_message_text(msg) for msg in window)
    token_est = estimate_tokens(all_text)

    return {
        "action_sequence": action_sequence,
        "file_paths": file_paths,
        "has_test_failure": has_test_failure,
        "post_failure_action": post_failure_action,
        "deflection_count": deflection_count,
        "message_count": end - start,
        "token_estimate": token_est,
    }


def extract_session_features(
    session_file: Path,
    messages: list[dict[str, Any]],
    anchors: list[Anchor],
) -> dict[str, Any]:
    """Compute session-level summary features.

    Returns a dict describing the overall session, including friction score,
    duration, and tool usage distribution. The caller fills in total_events.
    """
    # Duration: parse ISO timestamps from first/last message
    session_duration_seconds: float | None = None
    timestamps: list[datetime] = []
    for msg in messages:
        raw_ts = msg.get("timestamp")
        if raw_ts:
            try:
                ts = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00"))
                timestamps.append(ts)
            except (ValueError, TypeError):
                pass
    if len(timestamps) >= 2:
        delta = timestamps[-1] - timestamps[0]
        session_duration_seconds = delta.total_seconds()

    # Tool distribution across all assistant messages
    tool_counts: Counter[str] = Counter()
    for msg in messages:
        if msg.get("type") != "assistant":
            continue
        tools = get_tool_names(msg)
        if tools:
            tool_counts.update(tools)
        else:
            tool_counts["text"] += 1

    friction_score = len(anchors) / len(messages) if messages else 0.0

    return {
        "session_file": str(session_file),
        "total_messages": len(messages),
        "total_anchors": len(anchors),
        "total_events": 0,  # filled in by caller
        "friction_score": friction_score,
        "session_duration_seconds": session_duration_seconds,
        "action_type_distribution": dict(tool_counts),
        "tool_diversity": len(tool_counts),
    }


def _build_control_event_id(session_file: Path, start_index: int) -> str:
    raw = f"{session_file}:control:{start_index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def extract_control_events(
    session_file: Path,
    messages: list[dict[str, Any]],
    anchors: list[Anchor],
    count: int = 5,
) -> list[dict[str, Any]]:
    """Extract negative-control events from anchor-free regions.

    Finds consecutive runs of 15+ messages that contain no anchor, then
    randomly samples up to `count` windows of 15-25 messages from those runs.
    Each returned event has is_control=True and the same structure as real events.
    """
    anchor_indices: set[int] = {a.index for a in anchors}
    n = len(messages)

    # Find contiguous anchor-free spans of 15+ messages
    free_regions: list[tuple[int, int]] = []  # (start, end) exclusive
    region_start: int | None = None
    for i in range(n):
        if i in anchor_indices:
            if region_start is not None and (i - region_start) >= 15:
                free_regions.append((region_start, i))
            region_start = None
        else:
            if region_start is None:
                region_start = i
    # Handle trailing region
    if region_start is not None and (n - region_start) >= 15:
        free_regions.append((region_start, n))

    if not free_regions:
        return []

    # Collect all valid window start positions from free regions
    candidate_starts: list[tuple[int, int]] = []  # (start, max_end)
    for region_start, region_end in free_regions:
        region_len = region_end - region_start
        # We need at least 15 messages for a window; slide through the region
        for offset in range(region_len - 14):
            win_start = region_start + offset
            win_end_max = min(win_start + 25, region_end)
            if win_end_max - win_start >= 15:
                candidate_starts.append((win_start, win_end_max))

    if not candidate_starts:
        return []

    chosen = random.sample(candidate_starts, min(count, len(candidate_starts)))
    events: list[dict[str, Any]] = []
    for win_start, win_end_max in chosen:
        win_end = random.randint(win_start + 15, win_end_max)
        structural = extract_structural_features(messages, win_start, win_end)
        event: dict[str, Any] = {
            "event_id": _build_control_event_id(session_file, win_start),
            "session_file": str(session_file),
            "anchor_index": None,
            "start_index": win_start,
            "end_index": win_end,
            "anchor_signal": None,
            "anchor_signal_type": None,
            "is_control": True,
            "messages": [
                _enrich_message(msg)
                for msg in messages[win_start:win_end]
            ],
            "structural_features": structural,
            "token_estimate": structural["token_estimate"],
        }
        events.append(event)
    return events


def build_event(
    session_file: Path,
    messages: list[dict[str, Any]],
    anchor: Anchor,
    start: int,
    end: int,
) -> dict[str, Any]:
    """Assemble a full event dict for a correction anchor."""
    raw_id = f"{session_file}:{anchor.index}"
    event_id = hashlib.sha256(raw_id.encode()).hexdigest()[:16]
    structural = extract_structural_features(messages, start, end)
    return {
        "event_id": event_id,
        "session_file": str(session_file),
        "anchor_index": anchor.index,
        "start_index": start,
        "end_index": end,
        "anchor_signal": anchor.phrase,
        "anchor_signal_type": anchor.signal_type,
        "is_control": False,
        "messages": [
            _enrich_message(msg)
            for msg in messages[start:end]
        ],
        "structural_features": structural,
        "token_estimate": structural["token_estimate"],
    }


def run(data_dir: Path, sessions_file: Path | None) -> None:
    """Extract events from Claude Code session traces.

    Args:
        data_dir: Output directory for events, controls, and session features.
        sessions_file: Optional JSON file listing sessions to process.
            If None, all local JSONL files are processed.
    """
    data_dir.mkdir(parents=True, exist_ok=True)

    events_path = data_dir / "events.jsonl"
    controls_path = data_dir / "control_events.jsonl"
    sessions_path = data_dir / "session_features.jsonl"

    if sessions_file:
        sample = json.loads(sessions_file.read_text())
        files = [Path(s["session_file"]) for s in sample]
    else:
        files = list_local_jsonl_files()

    processed_sessions: set[str] = load_processed_ids(events_path, key_field="session_file")

    total_files = 0
    total_anchors_found = 0
    total_events = 0
    total_controls = 0
    total_sessions = 0

    with (
        events_path.open("a", encoding="utf-8") as ev_fh,
        controls_path.open("a", encoding="utf-8") as ctrl_fh,
        sessions_path.open("a", encoding="utf-8") as sess_fh,
    ):
        for session_file in files:
            if str(session_file) in processed_sessions:
                continue
            total_files += 1
            if total_files % 100 == 0:
                click.echo(
                    f"Progress: {total_files} files processed …",
                    err=True,
                )

            raw_messages = load_messages_from_file(session_file)

            # Filter: keep only user/assistant, skip isMeta and other types
            messages = [
                msg
                for msg in raw_messages
                if msg.get("type") not in SKIP_TYPES and not msg.get("isMeta")
            ]

            if not messages:
                continue

            # Anchor detection
            raw_anchors = find_anchors(messages)
            merged = merge_anchors(raw_anchors)
            total_anchors_found += len(raw_anchors)

            # Build real events
            session_events: list[dict[str, Any]] = []
            for anchor in merged:
                start, end = extract_window(messages, anchor.index)
                event = build_event(session_file, messages, anchor, start, end)
                session_events.append(event)
                ev_fh.write(json.dumps(event) + "\n")
                total_events += 1

            # Session features
            sess_features = extract_session_features(session_file, messages, raw_anchors)
            sess_features = {**sess_features, "total_events": len(session_events)}
            sess_fh.write(json.dumps(sess_features) + "\n")
            total_sessions += 1

            # Control events for low-friction sessions
            if sess_features["friction_score"] < 0.001:
                controls = extract_control_events(session_file, messages, raw_anchors)
                for ctrl in controls:
                    ctrl_fh.write(json.dumps(ctrl) + "\n")
                    total_controls += 1

            ev_fh.flush()
            ctrl_fh.flush()
            sess_fh.flush()

    click.echo(
        f"\nDone.\n"
        f"  Files processed : {total_files}\n"
        f"  Total anchors   : {total_anchors_found}\n"
        f"  Total events    : {total_events}\n"
        f"  Total controls  : {total_controls}\n"
        f"  Total sessions  : {total_sessions}",
        err=True,
    )
