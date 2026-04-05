"""Mitigation stats: count prohibition rules across local and remote rule files."""

from collections import Counter
from pathlib import Path

from .ssh import _log, ssh_run

__all__ = ["collect_mitigation_stats"]

_PROHIBITION_PATTERNS = ["NEVER", "DO NOT", "MUST NOT", "FORBIDDEN", "CRITICAL"]


def collect_mitigation_stats(machines: list[dict[str, str]]) -> dict[str, int]:
    """Count NEVER rules and CRITICAL sections across all rule files (local + remote)."""
    _log("Analyzing mitigation stats across all machines...")

    local_projects = Path.home() / "projects"
    local_rule_files: list[Path] = []
    if local_projects.exists():
        local_rule_files.extend(local_projects.rglob("CLAUDE.md"))
        local_rule_files.extend(local_projects.rglob(".cursor/rules/*.mdc"))
        local_rule_files.extend(local_projects.rglob(".cursor/rules/*.md"))

    local_never_count = 0
    local_rule_file_count = len(local_rule_files)
    for rf in local_rule_files:
        try:
            text = rf.read_text(encoding="utf-8", errors="replace")
            for line in text.splitlines():
                if any(p in line for p in _PROHIBITION_PATTERNS):
                    local_never_count += 1
        except OSError as exc:
            _log(f"  WARNING: could not read {rf}: {exc}")

    remote_never_count = 0
    remote_rule_file_count = 0
    for machine in machines:
        host = machine["host"]
        name = machine["name"]
        remote_cmd = (
            "find ~/projects/ ~/ -maxdepth 6 "
            "\\( -name 'CLAUDE.md' -o -path '*/.cursor/rules/*.mdc' -o -path '*/.cursor/rules/*.md' \\) "
            "-not -path '*/node_modules/*' "
            "2>/dev/null | head -200"
        )
        rc, stdout, _ = ssh_run(host, remote_cmd)
        if rc != 0 or not stdout.strip():
            _log(f"  {name}: no rule files found or unreachable")
            continue
        files = [f for f in stdout.strip().splitlines() if f.strip()]
        remote_rule_file_count += len(files)
        for fpath in files:
            grep_cmd = f"grep -c -E 'NEVER|DO NOT|MUST NOT|FORBIDDEN|CRITICAL' '{fpath}' 2>/dev/null || echo 0"
            rc2, out2, _ = ssh_run(host, grep_cmd)
            if rc2 == 0 and out2.strip().isdigit():
                remote_never_count += int(out2.strip())

    total_rule_files = local_rule_file_count + remote_rule_file_count
    total_never_lines = local_never_count + remote_never_count

    rule_snippets: Counter[str] = Counter()
    for rf in local_rule_files:
        try:
            text = rf.read_text(encoding="utf-8", errors="replace")
            for line in text.splitlines():
                line_stripped = line.strip()
                if any(p in line_stripped for p in _PROHIBITION_PATTERNS) and len(line_stripped) > 20:
                    rule_snippets[line_stripped.lower()] += 1
        except OSError as exc:
            _log(f"  WARNING: could not read {rf}: {exc}")
    cross_repo_rules = sum(1 for _, c in rule_snippets.items() if c >= 3)

    _log(
        f"  Rule files: {total_rule_files} "
        f"(local: {local_rule_file_count}, remote: {remote_rule_file_count})"
    )
    _log(
        f"  Prohibition lines: {total_never_lines} "
        f"(local: {local_never_count}, remote: {remote_never_count})"
    )
    _log(f"  Cross-repo rules (3+ repos): {cross_repo_rules}")

    return {
        "mitigation_rule_files_total": total_rule_files,
        "mitigation_rule_files_local": local_rule_file_count,
        "mitigation_rule_files_remote": remote_rule_file_count,
        "mitigation_never_lines_total": total_never_lines,
        "mitigation_cross_repo_rules": cross_repo_rules,
    }
