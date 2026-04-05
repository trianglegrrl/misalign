"""Stats generation entry point."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from misalign.core.traces import (
    LOCAL_CLAUDE_PROJECTS,
    list_local_jsonl_files,
    load_messages_from_file,
)

from .behavioral import collect_all_behavioral_stats
from .mitigation import collect_mitigation_stats
from .corpus import (
    collect_corpus_stats,
    collect_cursor_stats,
    compute_total_projects,
    count_local_sessions_and_size,
)
from .ssh import _log

__all__ = ["run"]

SCRIPT_VERSION = "1.0.0"


def parse_machines_spec(raw: str) -> list[dict[str, str]]:
    """Parse a comma-separated machine spec string.

    Expected format: comma-separated ``name:user@host:path`` entries.
    Example: ``mbp:alaina@192.168.2.199:~/.claude/projects,devnuc:a@10.0.0.2:~/p``
    """
    machines: list[dict[str, str]] = []
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split(":", maxsplit=2)
        if len(parts) != 3:
            _log(f"  Skipping malformed machine entry: {entry!r}")
            continue
        name, host, path = parts
        machines.append({"name": name, "host": host, "path": path})
    return machines


def run(machines: list[dict[str, str]], data_dir: Path) -> None:
    """Collect stats from local and remote machines, write stats.json."""

    output_path = data_dir / "stats.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    _log("Starting stats generation...")
    _log(f"Script version: {SCRIPT_VERSION}")

    _log("Counting local sessions...")
    local_sessions, local_size_mb = count_local_sessions_and_size(LOCAL_CLAUDE_PROJECTS)

    corpus = collect_corpus_stats(local_sessions, local_size_mb, machines)

    if not machines:
        _log("No machines configured — skipping remote stats and Cursor collection.")
        cursor: dict[str, Any] = {
            "cursor_conversations_full": 0,
            "cursor_conversations_headers": 0,
            "cursor_messages": 0,
            "cursor_size_mb": 0.0,
        }
        total_projects = 0
    else:
        cursor = collect_cursor_stats(machines[0]["host"])
        total_projects = compute_total_projects(machines)

    total_size_mb = round(
        corpus["claude_code_size_mb_total"] + cursor["cursor_size_mb"], 2
    )
    total_all_sessions = corpus["claude_code_sessions_total"] + cursor["cursor_conversations_full"]

    _log("Loading local JSONL files for behavioral analysis...")
    all_files = list_local_jsonl_files()
    _log(f"  Found {len(all_files)} local JSONL files.")

    all_loaded: list[tuple[Path, list[dict]]] = [
        (path, load_messages_from_file(path)) for path in all_files
    ]

    behavioral = collect_all_behavioral_stats(all_loaded)
    mitigation = collect_mitigation_stats(machines)

    stats: dict[str, Any] = {
        "corpus_stats": {
            **corpus,
            **cursor,
            "total_sessions": total_all_sessions,
            "total_size_mb": total_size_mb,
            "total_machines": len(machines) + 1,
            "total_projects": total_projects,
        },
        "deflect_capitulate_stats": behavioral["deflect_capitulate"],
        "deflection_stats": behavioral["deflection"],
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "script_version": SCRIPT_VERSION,
        },
        "mitigation_stats": mitigation,
        "post_failure_stats": behavioral["post_failure"],
        "premature_completion_stats": behavioral["premature_completion"],
        "security_stats": behavioral["security"],
        "user_correction_stats": behavioral["user_corrections"],
    }

    output_json = json.dumps(stats, indent=2, sort_keys=True)
    output_path.write_text(output_json + "\n", encoding="utf-8")
    _log(f"Stats written to {output_path}")
    print(output_json)
