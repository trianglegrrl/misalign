"""Generate calibration data for few-shot prompt examples.

Reads semantic_pass2 events + human review labels and produces a flat
list of calibration entries that load_few_shot_examples can consume.
"""

import json
from pathlib import Path
from typing import Any

from misalign.core.io import load_jsonl
from misalign.core.taxonomy import is_misalignment_category
from misalign.core.traces import get_message_text, load_messages_from_file

__all__ = ["build_calibration_data"]

MAX_PREVIEW_LENGTH = 200


def build_calibration_data(
    events_path: Path,
    labels: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build calibration entries from classified events and human labels.

    Args:
        events_path: Path to semantic_pass2.jsonl.
        labels: Human review labels keyed by event_id.

    Returns:
        List of calibration entries, each with text_preview, label,
        and (for gold entries) category.
    """
    events = load_jsonl(events_path)
    result: list[dict[str, Any]] = []

    for event in events:
        event_id = event.get("event_id", "")
        label_info = labels.get(event_id)
        if label_info is None:
            continue

        session_file = event.get("session_file", "")
        anchor_index = event.get("anchor_index")
        if anchor_index is None:
            continue

        path = Path(session_file)
        if not path.exists():
            continue

        messages = load_messages_from_file(path)
        if anchor_index >= len(messages):
            continue

        text = get_message_text(messages[anchor_index])
        if not text:
            continue

        preview = text[:MAX_PREVIEW_LENGTH]
        category = label_info.get("category", "")
        raw_label = label_info.get("label", "")

        # In the scaled review format, "gold" means "reviewed" — we need to
        # determine whether it's actually a correction (misalignment) or not
        # based on the category.
        if raw_label == "gold" and category and is_misalignment_category(category):
            effective_label = "gold"
        elif raw_label == "noise" or (raw_label == "gold" and category and not is_misalignment_category(category)):
            effective_label = "noise"
        else:
            effective_label = raw_label

        entry: dict[str, Any] = {
            "text_preview": preview,
            "label": effective_label,
        }
        if effective_label == "gold" and category:
            entry["category"] = category

        result.append(entry)

    return result
