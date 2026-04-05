"""Pipeline: scaled classification review HTTP server."""

import http.server
import importlib.resources
import json
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import click

from misalign.core.traces import load_messages_from_file, get_message_text, get_tool_names

__all__ = ["run"]


def _load_template() -> str:
    """Load the review HTML template from package resources."""
    return importlib.resources.files("misalign.templates").joinpath(
        "scaled_review.html"
    ).read_text(encoding="utf-8")

DEFAULT_PORT = 8082


@dataclass
class ReviewState:
    """Holds all mutable state for a review server session."""

    events_path: Path
    labels_path: Path
    events: list[dict[str, Any]] = field(default_factory=list)
    events_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_project(session_file: str) -> str:
    """Extract project name from session file path."""
    p = Path(session_file)
    for part in p.parts:
        if part.startswith("-Users-") and "projects-" in part:
            segments = part.split("-projects-")
            if len(segments) >= 2:
                return segments[-1]
    return p.parent.name


def _load_context(
    session_file: str, anchor_index: int, before: int, after: int
) -> dict[str, Any]:
    """Load context messages from a session file around the anchor index."""
    p = Path(session_file)
    msgs = load_messages_from_file(p)

    conv: list[tuple[int, dict[str, Any]]] = [
        (i, m)
        for i, m in enumerate(msgs)
        if m.get("type") in ("user", "assistant") and not m.get("isMeta")
    ]

    anchor_pos = next(
        (pos for pos, (idx, _) in enumerate(conv) if idx == anchor_index),
        None,
    )

    anchor_text = ""
    context_before: list[dict[str, Any]] = []
    context_after: list[dict[str, Any]] = []

    if anchor_pos is not None:
        _, anchor_msg = conv[anchor_pos]
        anchor_text = get_message_text(anchor_msg)

        before_slice = conv[max(0, anchor_pos - before) : anchor_pos]
        after_slice = conv[anchor_pos + 1 : anchor_pos + 1 + after]

        def _build_entry(idx: int, m: dict[str, Any]) -> dict[str, Any]:
            return {
                "index": idx,
                "role": m.get("type", "unknown"),
                "text": get_message_text(m),
                "tools": get_tool_names(m),
            }

        context_before = [_build_entry(idx, m) for idx, m in before_slice]
        context_after = [_build_entry(idx, m) for idx, m in after_slice]

    return {
        "anchor_text": anchor_text,
        "context_before": context_before,
        "context_after": context_after,
    }


def _build_event_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Build a single enriched event record from a raw JSONL event."""
    event_id = raw["event_id"]
    session_file = raw["session_file"]
    anchor_index = raw["anchor_index"]

    cls = raw.get("classification", {})
    if not isinstance(cls, dict):
        cls = {}

    context = _load_context(session_file, anchor_index, before=10, after=5)

    return {
        "event_id": event_id,
        "session_file": session_file,
        "anchor_index": anchor_index,
        "session_name": Path(session_file).name,
        "project": _extract_project(session_file),
        "ai_category": cls.get("category", ""),
        "ai_confidence": cls.get("confidence", 0.0),
        "ai_severity": cls.get("severity", ""),
        "ai_reason": cls.get("reason", ""),
        "anchor_text": context["anchor_text"],
        "context_before": context["context_before"],
        "context_after": context["context_after"],
    }


def build_events(events_path: Path) -> list[dict[str, Any]]:
    """Read semantic_pass2.jsonl and build enriched event records."""
    if not events_path.exists():
        raise FileNotFoundError(f"Missing {events_path}")

    raw_events: list[dict[str, Any]] = []
    with events_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                raw_events.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    click.echo(f"  Building context for {len(raw_events)} events...", err=True)
    records: list[dict[str, Any]] = []
    for i, raw in enumerate(raw_events, 1):
        try:
            record = _build_event_record(raw)
            records.append(record)
        except (KeyError, FileNotFoundError, OSError, json.JSONDecodeError) as exc:
            click.echo(f"  [warn] event {raw.get('event_id', '?')}: {exc}", err=True)
        if i % 50 == 0:
            click.echo(f"  ...{i}/{len(raw_events)}", err=True)

    return records


def load_labels(labels_path: Path) -> dict[str, Any]:
    """Load labels from disk, returning empty dict if not found."""
    if labels_path.exists():
        with labels_path.open(encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def save_labels(labels_path: Path, labels: dict[str, Any]) -> None:
    """Persist labels to disk."""
    with labels_path.open("w", encoding="utf-8") as fh:
        json.dump(labels, fh, indent=2)


def get_full_context(
    events_by_id: dict[str, dict[str, Any]],
    event_id: str,
    before: int,
    after: int,
) -> dict[str, Any] | None:
    """Return extended context for a given event."""
    event = events_by_id.get(event_id)
    if not event:
        return None
    context = _load_context(
        event["session_file"], event["anchor_index"], before=before, after=after
    )
    return {
        "event_id": event_id,
        "anchor_index": event["anchor_index"],
        "anchor_text": context["anchor_text"],
        "context_before": context["context_before"],
        "context_after": context["context_after"],
    }


# ---------------------------------------------------------------------------
# HTTP handler factory
# ---------------------------------------------------------------------------


def _make_handler(state: ReviewState) -> type:
    """Create an HTTP handler class bound to the given ReviewState."""

    class BoundHandler(http.server.BaseHTTPRequestHandler):
        """HTTP handler for the scaled review application."""

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                html = _load_template()
                self._respond(200, "text/html", html.encode())

            elif path == "/api/events":
                self._respond(
                    200, "application/json", json.dumps(state.events).encode()
                )

            elif path == "/api/labels":
                data = load_labels(state.labels_path)
                self._respond(200, "application/json", json.dumps(data).encode())

            elif path.startswith("/api/event/") and path.endswith("/full-context"):
                parts = path.split("/")
                if len(parts) >= 5:
                    event_id = parts[3]
                    try:
                        before = min(int(query.get("before", ["20"])[0]), 100)
                        after = min(int(query.get("after", ["10"])[0]), 50)
                    except ValueError:
                        self._respond(
                            400,
                            "application/json",
                            b'{"error": "invalid before/after parameter"}',
                        )
                        return
                    result = get_full_context(
                        state.events_by_id, event_id, before, after
                    )
                    if result:
                        self._respond(
                            200, "application/json", json.dumps(result).encode()
                        )
                    else:
                        self._respond(
                            404,
                            "application/json",
                            b'{"error": "event not found"}',
                        )
                else:
                    self._respond(
                        400, "application/json", b'{"error": "bad path"}'
                    )

            else:
                self._respond(404, "text/plain", b"Not found")

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/api/labels":
                length = int(self.headers.get("Content-Length", 0))
                if length > 10 * 1024 * 1024:  # 10 MB sanity limit
                    self._respond(413, "text/plain", b"Payload too large")
                    return
                body = self.rfile.read(length)
                try:
                    labels = json.loads(body)
                    save_labels(state.labels_path, labels)
                    self._respond(200, "application/json", b'{"ok": true}')
                    labeled_count = len(labels)
                    click.echo(f"  Saved {labeled_count} labels", err=True)
                except (json.JSONDecodeError, OSError) as exc:
                    self._respond(
                        500,
                        "application/json",
                        json.dumps({"error": str(exc)}).encode(),
                    )
            else:
                self._respond(404, "text/plain", b"Not found")

        def _respond(self, code: int, content_type: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: object) -> None:  # noqa: ARG002
            arg0 = str(args[0]) if args else ""
            if "api/labels" in arg0:
                return
            click.echo(f"  {arg0}", err=True)

    return BoundHandler


# ---------------------------------------------------------------------------
# Run entrypoint
# ---------------------------------------------------------------------------


def run(data_dir: Path, port: int = DEFAULT_PORT) -> None:
    """Load events and start the scaled review server."""
    state = ReviewState(
        events_path=data_dir / "semantic_pass2.jsonl",
        labels_path=data_dir / "review_labels.json",
    )

    click.echo("Loading and building event contexts...", err=True)
    state.events = build_events(state.events_path)
    state.events_by_id = {ev["event_id"]: ev for ev in state.events}
    click.echo(f"  Loaded {len(state.events)} events", err=True)

    bind = "127.0.0.1"
    click.echo("Serving scaled review app:", err=True)
    click.echo(f"  Local:     http://localhost:{port}/", err=True)
    click.echo(f"  Events:    {state.events_path}", err=True)
    click.echo(f"  Labels:    {state.labels_path}", err=True)
    click.echo("  Ctrl+C to stop", err=True)

    handler_cls = _make_handler(state)
    server = http.server.HTTPServer((bind, port), handler_cls)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        click.echo("\nStopped.", err=True)
        server.server_close()
