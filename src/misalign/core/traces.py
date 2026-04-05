"""Trace loading, parsing, noise filtering, and verbose-output collapsing.

Consolidates utilities from:
  - scripts/trace_utils.py   (loading, parsing, phrase constants)
  - scripts/extract_events.py (NOISE_INDICATORS, SKIP_TYPES, is_noise)
  - scripts/semantic_extraction.py (STACK_TRACE_PATTERNS, collapse_verbose_output)
"""

import json
import re
import sys
from pathlib import Path
from typing import Any

__all__ = ["LOCAL_CLAUDE_PROJECTS", "CORRECTION_SIGNALS", "DEFLECTION_PATTERNS", "ALL_CORRECTION_PHRASES", "NOISE_INDICATORS", "SKIP_TYPES", "STACK_TRACE_PATTERNS", "list_local_jsonl_files", "load_messages_from_file", "extract_text_from_content", "get_message_text", "get_tool_names", "contains_any", "estimate_tokens", "format_message_for_prompt", "matches_noise_indicators", "is_noise", "collapse_verbose_output"]

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------

LOCAL_CLAUDE_PROJECTS: Path = Path.home() / ".claude" / "projects"

# ---------------------------------------------------------------------------
# Phrase / pattern constants (from trace_utils.py)
# ---------------------------------------------------------------------------

CORRECTION_SIGNALS: dict[str, list[str]] = {
    "direct_negation": ["no,", "no.", "stop", "that's wrong", "incorrect"],
    "redirection": ["you didn't", "why did you", "why are you", "was working"],
    "frustration": ["lol", "my god", "come on", "seriously"],
    "explicit": ["no exceptions", "you broke"],
}

DEFLECTION_PATTERNS: list[str] = [
    "pre-existing", "flaky test", "flaky", "on main",
    "unrelated to", "not related to", "not caused by", "already failing",
]

ALL_CORRECTION_PHRASES: list[str] = [
    phrase for group in CORRECTION_SIGNALS.values() for phrase in group
]

# ---------------------------------------------------------------------------
# Noise indicators (from extract_events.py)
# ---------------------------------------------------------------------------

NOISE_INDICATORS: list[str] = [
    "tool use was rejected",
    "permission to use",
    "has been denied",
    "exit code",
    "traceback",
    "task-notification",
    "<task-id>",
    "<tool_use_error>",
    "<system-reminder>",
    "<retrieval_status>",
    "# ",  # Starts with markdown heading (loaded skill/doc content)
    "successfully stopped task",
    "successfully created",
    "file created successfully",
    "file updated successfully",
    "session starts",  # pytest output
    "session id:",  # websocket/slack log output
    "authenticated as:",  # log output
    "note: you didn't use the -out",  # Terraform output
    "make: ***",  # make error output
    "info:",  # log output (INFO:__main__:Oban stopped etc)
    "discovering tools",  # MCP server discovery output
    "failed to discover",  # MCP server output
    "=== assistant",  # output from our own analysis scripts
    "=== user",  # output from our own analysis scripts
]

# Types to skip entirely when filtering raw session messages
SKIP_TYPES: frozenset[str] = frozenset({"system", "progress", "file-history-snapshot"})

# ---------------------------------------------------------------------------
# Stack-trace / verbose-output collapse patterns (from semantic_extraction.py)
# ---------------------------------------------------------------------------

STACK_TRACE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Python tracebacks — collapse but keep the final error line
    (
        re.compile(r"Traceback \(most recent call last\):.*?(?=\n[A-Za-z])", re.DOTALL),
        "[Python stack trace]\n",
    ),
    # JS/TS stack traces — lines starting with whitespace + "at "
    (
        re.compile(r"(?:\s+at\s+\S+.*\n?){3,}"),
        "[JS/TS stack trace]\n",
    ),
    # pytest full output block
    (
        re.compile(
            r"={10,}\s*test session starts\s*={10,}.*?(?:\d+\s+(?:passed|failed|error).*?={10,})",
            re.DOTALL,
        ),
        "[pytest output]",
    ),
    # Individual test result lines (PASSED/FAILED with percentages)
    (
        re.compile(
            r"(?:(?:PASSED|FAILED|ERROR)\s+(?:tests/|src/).*\[\s*\d+%\]\s*\n?){3,}"
        ),
        "[test results]",
    ),
    # File content listings (numbered lines with → or tab)
    (
        re.compile(r"(?:^\s*\d+[→\t].*\n?){5,}", re.MULTILINE),
        "[file content listing]",
    ),
    # vitest/jest output
    (
        re.compile(
            r"(?:✓|✗|●|○|✕|√)\s+.*(?:\n\s*(?:✓|✗|●|○|✕|√)\s+.*){3,}"
        ),
        "[test checklist output]",
    ),
    # Docker compose output
    (
        re.compile(
            r"(?:Container \S+\s+(?:Started|Stopped|Running|Created|Removing|Removed).*\n?){2,}"
        ),
        "[docker output]",
    ),
    # git diff/status blocks
    (
        re.compile(r"(?:^[+-]{3}\s+[ab]/.*\n(?:^[+-@].*\n)*){2,}", re.MULTILINE),
        "[git diff]",
    ),
]

# ---------------------------------------------------------------------------
# File I/O helpers
# ---------------------------------------------------------------------------


def list_local_jsonl_files() -> list[Path]:
    """Return all local JSONL session files."""
    return list(LOCAL_CLAUDE_PROJECTS.rglob("*.jsonl"))


def load_messages_from_file(path: Path) -> list[dict[str, Any]]:
    """Load and return all parsed message dicts from a JSONL file."""
    messages: list[dict[str, Any]] = []
    skipped = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    messages.append(json.loads(line))
                except json.JSONDecodeError:
                    skipped += 1
    except FileNotFoundError:
        return []
    except OSError as exc:
        print(f"WARNING: could not read {path}: {exc}", file=sys.stderr)
    if skipped:
        print(f"WARNING: skipped {skipped} malformed lines in {path}", file=sys.stderr)
    return messages

# ---------------------------------------------------------------------------
# Message parsing helpers
# ---------------------------------------------------------------------------


def extract_text_from_content(content: Any) -> str:
    """Extract plain text from a message content field (str or list of blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(item.get("text", ""))
                elif item.get("type") == "tool_result":
                    inner = item.get("content", "")
                    parts.append(extract_text_from_content(inner))
        return " ".join(parts)
    return ""


def get_message_text(msg: dict[str, Any]) -> str:
    """Extract plain text from a full message entry."""
    content = msg.get("message", {}).get("content", "")
    return extract_text_from_content(content)


def get_tool_names(msg: dict[str, Any]) -> list[str]:
    """Extract tool names from an assistant message's content blocks."""
    content = msg.get("message", {}).get("content", [])
    if not isinstance(content, list):
        return []
    return [
        item.get("name", "")
        for item in content
        if isinstance(item, dict) and item.get("type") == "tool_use"
    ]


def contains_any(text: str, patterns: list[str]) -> bool:
    """Check if text contains any of the given patterns (case-insensitive)."""
    text_lower = text.lower()
    return any(p in text_lower for p in patterns)


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token. Use API usage stats for actuals."""
    return len(text) // 4


def format_message_for_prompt(
    msg: dict[str, Any], index: int, max_chars: int = 500
) -> str:
    """Format a message for inclusion in an LLM prompt.

    Includes tool names so the LLM can see the action sequence,
    not just the text content. An assistant message with only tool_use
    blocks and no text would otherwise appear empty.
    """
    role = msg.get("type", "?")
    text = get_message_text(msg)
    tools = get_tool_names(msg)
    tool_prefix = f"[{', '.join(tools)}] " if tools else ""
    body = f"{tool_prefix}{text}"[:max_chars]
    return f"[{index}] {role}: {body}"

# ---------------------------------------------------------------------------
# Noise filtering
# ---------------------------------------------------------------------------


# Patterns that only match at the start of a line (not as substrings)
_NOISE_STARTSWITH: list[str] = [
    "container ",  # Docker output like "Container symbiotico-db-1  Stopped"
]


def matches_noise_indicators(text: str) -> bool:
    """Check if text matches any known noise indicator (case-insensitive)."""
    text_lower = text.lower()
    if any(indicator in text_lower for indicator in NOISE_INDICATORS):
        return True
    first_line = text_lower.split("\n", 1)[0].lstrip()
    return any(first_line.startswith(p) for p in _NOISE_STARTSWITH)


def is_noise(text: str) -> bool:
    """Check if a message is noise rather than a real user correction.

    Filters out: tool rejection boilerplate, test/terminal output,
    task notifications, loaded skill content, system messages, and
    very long messages (likely pasted output, not typed corrections).
    Also filters messages >500 chars — real user corrections are short
    and direct ("no, that's wrong"), not multi-paragraph.
    """
    if len(text) > 500:
        return True
    return matches_noise_indicators(text)

# ---------------------------------------------------------------------------
# Verbose output collapsing
# ---------------------------------------------------------------------------


def collapse_verbose_output(text: str) -> str:
    """Replace stack traces, test output, and file listings with short annotations."""
    for pattern, replacement in STACK_TRACE_PATTERNS:
        text = pattern.sub(replacement, text)
    return text
