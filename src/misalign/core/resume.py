"""Resumability helpers for pipeline stages."""

import json
import sys
from pathlib import Path

__all__ = ["load_processed_ids", "append_jsonl"]


def load_processed_ids(path: Path, key_field: str = "event_id") -> set[str]:
    """Load already-processed IDs from a JSONL output file."""
    if not path.exists():
        return set()
    ids: set[str] = set()
    skipped = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                val = record.get(key_field)
                if val is not None:
                    ids.add(str(val))
            except json.JSONDecodeError:
                skipped += 1
    if skipped:
        total_lines = len(ids) + skipped
        print(f"WARNING: skipped {skipped} malformed lines in {path}", file=sys.stderr)
        if total_lines > 0 and skipped > total_lines * 0.1:
            raise RuntimeError(
                f"{path}: {skipped}/{total_lines} lines corrupt — refusing to resume. "
                "Fix or remove the output file before retrying."
            )
    return ids


def append_jsonl(path: Path, record: dict) -> None:
    """Append a single JSON record to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
