"""Corpus-level stats: session counts, sizes, project counts, and Cursor stats."""

import importlib.resources
from pathlib import Path
from typing import Any

from misalign.core.traces import LOCAL_CLAUDE_PROJECTS

from .ssh import _log, ssh_run

__all__ = ["count_local_sessions_and_size", "collect_corpus_stats", "compute_total_projects", "collect_cursor_stats"]


def count_local_sessions_and_size(projects_root: Path) -> tuple[int, float]:
    """Count JSONL session files and total size in MB under a projects root."""
    jsonl_files = list(projects_root.rglob("*.jsonl"))
    session_count = len(jsonl_files)
    total_bytes = sum(f.stat().st_size for f in jsonl_files if f.is_file())
    size_mb = round(total_bytes / (1024 * 1024), 2)
    return session_count, size_mb


def count_remote_sessions_and_size(machine: dict[str, str]) -> tuple[int, float]:
    """Count JSONL sessions and size on a remote machine via SSH."""
    host = machine["host"]
    path = machine["path"]
    name = machine["name"]

    _log(f"Connecting to {name} ({host})...")

    remote_cmd = (
        f"python3 -c \""
        f"import glob, os; "
        f"files = glob.glob(os.path.expanduser('{path}/**/*.jsonl'), recursive=True); "
        f"size = sum(os.path.getsize(f) for f in files if os.path.isfile(f)); "
        f"print(len(files), size)"
        f"\""
    )

    rc, stdout, stderr = ssh_run(host, remote_cmd)
    if rc != 0:
        _log(f"WARNING: Could not reach {name} ({host}): {stderr.strip()}")
        return 0, 0.0

    try:
        parts = stdout.strip().split()
        count = int(parts[0])
        size_mb = round(int(parts[1]) / (1024 * 1024), 2)
        _log(f"  {name}: {count} sessions, {size_mb} MB")
        return count, size_mb
    except (IndexError, ValueError) as exc:
        _log(f"WARNING: Failed to parse response from {name}: {exc!r} (got: {stdout!r})")
        return 0, 0.0


def collect_corpus_stats(
    local_sessions: int,
    local_size_mb: float,
    machines: list[dict[str, str]],
) -> dict[str, Any]:
    """Collect session counts and sizes from all machines."""
    _log("Collecting remote corpus stats...")

    remote_counts: list[tuple[str, int, float]] = []
    for machine in machines:
        count, size = count_remote_sessions_and_size(machine)
        remote_counts.append((machine["name"], count, size))

    total_sessions = local_sessions + sum(c for _, c, _ in remote_counts)
    total_size = round(local_size_mb + sum(s for _, _, s in remote_counts), 2)

    _log(f"Local: {local_sessions} sessions, {local_size_mb} MB")
    _log(f"Total CC sessions: {total_sessions}, {total_size} MB")

    result: dict[str, Any] = {
        "claude_code_sessions_local": local_sessions,
        "claude_code_size_mb_local": local_size_mb,
        "claude_code_sessions_total": total_sessions,
        "claude_code_size_mb_total": total_size,
    }
    for name, count, size in remote_counts:
        result[f"claude_code_sessions_{name}"] = count
        result[f"claude_code_size_mb_{name}"] = size

    return result


def compute_total_projects(
    machines: list[dict[str, str]],
) -> int:
    """Count distinct project directories across all machines."""
    local_dirs: set[str] = set()
    if LOCAL_CLAUDE_PROJECTS.exists():
        local_dirs = {d.name for d in LOCAL_CLAUDE_PROJECTS.iterdir() if d.is_dir()}

    remote_dirs: set[str] = set()
    for machine in machines:
        host = machine["host"]
        path = machine["path"]
        rc, stdout, _ = ssh_run(host, f"ls -1 {path} 2>/dev/null || true")
        if rc == 0 and stdout.strip():
            for line in stdout.strip().splitlines():
                name = line.strip()
                if name:
                    remote_dirs.add(name)

    total = len(local_dirs | remote_dirs)
    _log(
        f"  Distinct projects: {total} "
        f"(local: {len(local_dirs)}, remote unique: {len(remote_dirs - local_dirs)})"
    )
    return total


def _load_remote_cursor_script() -> str:
    """Load the remote Cursor stats script from package resources."""
    return importlib.resources.files("misalign.pipeline.stats").joinpath(
        "remote_cursor_stats.py"
    ).read_text(encoding="utf-8")


def collect_cursor_stats(mbp_host: str) -> dict[str, Any]:
    """Collect Cursor conversation and message counts from the MacBook Pro."""
    _log("Collecting Cursor stats from MacBook Pro...")

    script = _load_remote_cursor_script()
    remote_cmd = f"python3 - <<'PYEOF'\n{script}\nPYEOF"

    rc, stdout, stderr = ssh_run(mbp_host, remote_cmd)
    if rc != 0:
        _log(f"WARNING: Could not collect Cursor stats from MBP: {stderr.strip()}")
        return {
            "cursor_conversations_full": 0,
            "cursor_conversations_headers": 0,
            "cursor_messages": 0,
            "cursor_size_mb": 0.0,
        }

    try:
        parts = stdout.strip().split()
        result = {
            "cursor_conversations_full": int(parts[0]),
            "cursor_conversations_headers": int(parts[1]),
            "cursor_messages": int(parts[2]),
            "cursor_size_mb": float(parts[3]),
        }
        _log(
            f"  Cursor: {result['cursor_conversations_full']} full convos, "
            f"{result['cursor_conversations_headers']} header convos, "
            f"{result['cursor_messages']} messages, {result['cursor_size_mb']} MB"
        )
        return result
    except (IndexError, ValueError) as exc:
        _log(f"WARNING: Failed to parse Cursor stats: {exc!r} (got: {stdout!r})")
        return {
            "cursor_conversations_full": 0,
            "cursor_conversations_headers": 0,
            "cursor_messages": 0,
            "cursor_size_mb": 0.0,
        }
