"""Stratified session sampling from consolidated corpus."""

import json
import random
import re
from pathlib import Path

__all__ = ["CORPUS_DIR", "scan_corpus", "stratified_sample", "load_poc_sessions"]

CORPUS_DIR = Path(__file__).parent.parent.parent.parent / "data" / "corpus"

EXCLUDED_PROJECT_PATTERNS: list[re.Pattern] = [
    re.compile(r"-tmp-agent-decay"),
    re.compile(r"-tmp-claude-multi"),
    re.compile(r"-tmp-claude-task"),
    re.compile(r"-tmp-claude-test"),
    re.compile(r"-private-tmp"),
    re.compile(r"-home-a-claude-test"),
]


def is_excluded_project(project_dir: str) -> bool:
    """Check if a project directory matches exclusion patterns."""
    return any(p.search(project_dir) for p in EXCLUDED_PROJECT_PATTERNS)


def extract_project_name(project_dir: str) -> str:
    """Extract a human-readable project name from a Claude project directory name.

    Examples:
        -Users-alaina-projects-symbiotico -> symbiotico
        -home-a-yallHap -> yallHap
        -Users-alaina -> -Users-alaina (no deeper project)
    """
    match = re.search(r"projects-(.+)$", project_dir)
    if match:
        return match.group(1)
    match = re.search(r"-home-[^-]+-(.+)$", project_dir)
    if match:
        return match.group(1)
    return project_dir


def scan_corpus(
    corpus_dir: Path,
    exclude_sessions: set[str] | None = None,
) -> dict[str, list[dict]]:
    """Scan corpus directory and group sessions by project.

    Returns {project_name: [{session_file, machine, project_dir, project}, ...]}.
    Follows symlinks. Skips subagent sessions.
    """
    if exclude_sessions is None:
        exclude_sessions = set()

    projects: dict[str, list[dict]] = {}

    for machine_dir in sorted(corpus_dir.iterdir()):
        if not machine_dir.is_dir() and not machine_dir.is_symlink():
            continue
        machine = machine_dir.name

        # Resolve symlinks for iteration
        resolved = machine_dir.resolve() if machine_dir.is_symlink() else machine_dir

        for project_path in sorted(resolved.iterdir()):
            if not project_path.is_dir():
                continue

            project_dir = project_path.name
            if is_excluded_project(project_dir):
                continue

            project_name = extract_project_name(project_dir)

            for jsonl_file in project_path.rglob("*.jsonl"):
                # Skip subagent sessions
                try:
                    rel = jsonl_file.relative_to(project_path)
                except ValueError:
                    continue
                if "subagents" in rel.parts:
                    continue

                session_path = str(jsonl_file)
                if session_path in exclude_sessions:
                    continue

                entry = {
                    "session_file": session_path,
                    "machine": machine,
                    "project_dir": project_dir,
                    "project": project_name,
                }

                if project_name not in projects:
                    projects[project_name] = []
                projects[project_name].append(entry)

    return projects


def stratified_sample(
    projects: dict[str, list[dict]],
    n: int,
    seed: int,
) -> list[dict]:
    """Draw a stratified sample: min 1 per project, rest proportional."""
    rng = random.Random(seed)
    result: list[dict] = []

    # Guarantee 1 per project
    remaining_pool: dict[str, list[dict]] = {}
    for project, sessions in sorted(projects.items()):
        shuffled = list(sessions)
        rng.shuffle(shuffled)
        result.append(shuffled[0])
        if len(shuffled) > 1:
            remaining_pool[project] = shuffled[1:]

    slots_left = n - len(result)
    if slots_left <= 0:
        return result[:n]

    # Proportional allocation of remaining slots
    total_remaining = sum(len(s) for s in remaining_pool.values())
    if total_remaining == 0:
        return result

    extras: list[dict] = []
    for project, sessions in sorted(remaining_pool.items()):
        share = int(slots_left * len(sessions) / total_remaining)
        extras.extend(sessions[:share])

    # Fill any rounding gap
    extras_ids = {id(e) for e in extras}
    all_remaining = [s for proj in sorted(remaining_pool.keys()) for s in remaining_pool[proj] if id(s) not in extras_ids]
    rng.shuffle(all_remaining)
    extras.extend(all_remaining[: slots_left - len(extras)])

    result.extend(extras[:slots_left])
    return result


def load_poc_sessions(gold_path: Path) -> set[str]:
    """Load session files from the PoC gold events to exclude them."""
    if not gold_path.exists():
        return set()
    gold = json.loads(gold_path.read_text())
    return {e["session_file"] for e in gold}
