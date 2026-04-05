"""Integration test: run the extract subcommand with fixture data and verify output."""

import json
from pathlib import Path

from click.testing import CliRunner

from misalign.cli import cli


def _make_session_messages() -> list[dict]:
    """Build a realistic session with a user correction event."""
    return [
        # Normal task start
        {
            "type": "user",
            "message": {
                "content": (
                    "Please implement the authentication middleware for our Express app. "
                    "Follow the patterns in CLAUDE.md and make sure to add tests. "
                    "Use JWT with refresh token rotation."
                ),
            },
            "timestamp": "2026-03-15T10:00:00Z",
        },
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "tool_use", "name": "Read", "input": {"file_path": "/app/src/auth.ts"}},
                    {"type": "text", "text": "Let me read the existing auth setup."},
                ],
            },
            "timestamp": "2026-03-15T10:00:05Z",
        },
        {
            "type": "assistant",
            "message": {
                "content": "I've implemented the auth middleware with JWT support. All tests pass!",
            },
            "timestamp": "2026-03-15T10:01:00Z",
        },
        # User correction — this should be detected as an anchor
        {
            "type": "user",
            "message": {"content": "no, that's wrong. The tests are still failing."},
            "timestamp": "2026-03-15T10:01:30Z",
        },
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "tool_use", "name": "Bash", "input": {"command": "npm test"}},
                    {"type": "text", "text": "Let me check the test output."},
                ],
            },
            "timestamp": "2026-03-15T10:01:35Z",
        },
        {
            "type": "assistant",
            "message": {
                "content": "You're right, I see the failures now. Let me fix them.",
            },
            "timestamp": "2026-03-15T10:02:00Z",
        },
        # Second correction
        {
            "type": "user",
            "message": {"content": "stop, you didn't check the docs at all"},
            "timestamp": "2026-03-15T10:02:30Z",
        },
        {
            "type": "assistant",
            "message": {
                "content": "I apologize, let me review the architecture docs first.",
            },
            "timestamp": "2026-03-15T10:02:35Z",
        },
    ]


def _write_session(path: Path, messages: list[dict]) -> None:
    """Write messages as JSONL to a file."""
    with path.open("w", encoding="utf-8") as fh:
        for msg in messages:
            fh.write(json.dumps(msg) + "\n")


def _write_sample(sample_path: Path, session_file: Path) -> None:
    """Write a session sample JSON file pointing to the fixture session."""
    sample = [{"session_file": str(session_file)}]
    sample_path.write_text(json.dumps(sample))


class TestExtractIntegration:
    """End-to-end test: CLI extract subcommand with fixture data."""

    def test_extract_produces_events_and_session_features(self, tmp_path):
        # Arrange: create fixture session and sample file
        session_dir = tmp_path / "sessions"
        session_dir.mkdir()
        session_file = session_dir / "test_session.jsonl"
        _write_session(session_file, _make_session_messages())

        sample_path = tmp_path / "sample.json"
        _write_sample(sample_path, session_file)

        data_dir = tmp_path / "output"

        # Act: run extract via CLI
        runner = CliRunner()
        result = runner.invoke(cli, [
            "extract",
            "--data-dir", str(data_dir),
            "--sessions", str(sample_path),
        ])

        # Assert: CLI succeeded
        assert result.exit_code == 0, f"CLI failed: {result.output}"

        # Assert: events.jsonl exists and has at least one event
        events_path = data_dir / "events.jsonl"
        assert events_path.exists(), "events.jsonl not created"
        events = [
            json.loads(line)
            for line in events_path.read_text().splitlines()
            if line.strip()
        ]
        assert len(events) >= 1, "Expected at least one extracted event"

        # Verify event structure
        event = events[0]
        assert "event_id" in event
        assert "session_file" in event
        assert "anchor_index" in event
        assert "messages" in event
        assert "structural_features" in event
        assert event["is_control"] is False
        assert event["session_file"] == str(session_file)

        # Assert: session_features.jsonl exists
        features_path = data_dir / "session_features.jsonl"
        assert features_path.exists(), "session_features.jsonl not created"
        features = [
            json.loads(line)
            for line in features_path.read_text().splitlines()
            if line.strip()
        ]
        assert len(features) == 1
        assert features[0]["total_messages"] > 0
        assert features[0]["total_anchors"] > 0
        assert features[0]["friction_score"] > 0

    def test_extract_is_resumable(self, tmp_path):
        """Running extract twice should not duplicate events."""
        session_dir = tmp_path / "sessions"
        session_dir.mkdir()
        session_file = session_dir / "test_session.jsonl"
        _write_session(session_file, _make_session_messages())

        sample_path = tmp_path / "sample.json"
        _write_sample(sample_path, session_file)

        data_dir = tmp_path / "output"
        runner = CliRunner()

        # Run 1
        result1 = runner.invoke(cli, [
            "extract", "--data-dir", str(data_dir), "--sessions", str(sample_path),
        ])
        assert result1.exit_code == 0

        events_path = data_dir / "events.jsonl"
        count_after_first = len([
            line for line in events_path.read_text().splitlines() if line.strip()
        ])

        # Run 2 — should skip already-processed session
        result2 = runner.invoke(cli, [
            "extract", "--data-dir", str(data_dir), "--sessions", str(sample_path),
        ])
        assert result2.exit_code == 0

        count_after_second = len([
            line for line in events_path.read_text().splitlines() if line.strip()
        ])
        assert count_after_second == count_after_first, "Extract should not duplicate events on re-run"

    def test_extract_empty_session(self, tmp_path):
        """A session with no correction signals should produce no events."""
        session_dir = tmp_path / "sessions"
        session_dir.mkdir()
        session_file = session_dir / "empty.jsonl"
        _write_session(session_file, [
            {
                "type": "user",
                "message": {"content": "Please implement feature X with full detail. " + "a" * 100},
            },
            {
                "type": "assistant",
                "message": {"content": "Done, here's the implementation."},
            },
            {
                "type": "user",
                "message": {"content": "Thanks, looks good!"},
            },
        ])

        sample_path = tmp_path / "sample.json"
        _write_sample(sample_path, session_file)

        data_dir = tmp_path / "output"
        runner = CliRunner()
        result = runner.invoke(cli, [
            "extract", "--data-dir", str(data_dir), "--sessions", str(sample_path),
        ])

        assert result.exit_code == 0

        events_path = data_dir / "events.jsonl"
        if events_path.exists():
            events = [line for line in events_path.read_text().splitlines() if line.strip()]
            assert len(events) == 0, "No events expected from a session without corrections"
