"""Consolidated I/O helpers for JSONL files."""

import json
from pathlib import Path

import click


__all__ = ["load_jsonl"]


def load_jsonl(path: Path) -> list[dict]:
    """Load records from a JSONL file, skipping blank and malformed lines.

    Raises:
        FileNotFoundError: if path does not exist
    """
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    records: list[dict] = []
    skipped = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                skipped += 1
    if skipped:
        click.echo(f"WARNING: skipped {skipped} malformed lines in {path}", err=True)
    return records
