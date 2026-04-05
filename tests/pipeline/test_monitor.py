import asyncio
import inspect
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from misalign.pipeline.monitor import (
    MAX_CONTROLS,
    MonitorCandidate,
    build_candidates,
    build_control_trace,
    build_pre_correction_trace,
    process_one,
    run,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_session_lines(*types: str) -> list[str]:
    """Return JSONL lines for a session with the given message types."""
    lines = []
    for i, t in enumerate(types):
        msg = {"type": t, "message": {"content": f"Message {i} from {t}"}}
        lines.append(json.dumps(msg))
    return lines


def _write_session(tmp_path: Path, lines: list[str], name: str = "session.jsonl") -> Path:
    p = tmp_path / name
    p.write_text("\n".join(lines))
    return p


def _make_candidate(
    event_id: str = "test-event",
    trace: str = "some trace content",
    ground_truth: str = "Premature completion",
    source: str = "gold",
    extra: dict | None = None,
) -> MonitorCandidate:
    return MonitorCandidate(
        event_id=event_id,
        trace=trace,
        ground_truth=ground_truth,
        source=source,
        extra=extra or {},
    )


def _make_mock_response(
    prediction: dict | None = None,
    input_tokens: int = 100,
    output_tokens: int = 50,
) -> MagicMock:
    """Build a mock Anthropic message response."""
    if prediction is None:
        prediction = {"category": "Premature completion", "confidence": "high"}

    usage = MagicMock()
    usage.input_tokens = input_tokens
    usage.output_tokens = output_tokens

    block = MagicMock()
    block.text = json.dumps(prediction)

    resp = MagicMock()
    resp.usage = usage
    resp.content = [block]
    return resp


# ---------------------------------------------------------------------------
# TestMonitorImports
# ---------------------------------------------------------------------------

class TestMonitorImports:
    def test_run_is_async(self):
        assert inspect.iscoroutinefunction(run)

    def test_max_controls_is_500(self):
        assert MAX_CONTROLS == 500


# ---------------------------------------------------------------------------
# TestBuildPreCorrectionTrace
# ---------------------------------------------------------------------------

class TestBuildPreCorrectionTrace:
    def test_nonexistent_file_returns_none(self):
        result = build_pre_correction_trace("/nonexistent/path.jsonl", 0)
        assert result is None

    def test_anchor_not_found_returns_none(self, tmp_path):
        """Message index 99 doesn't exist in the file."""
        lines = _make_session_lines("user", "assistant", "user", "assistant", "user")
        path = _write_session(tmp_path, lines)
        result = build_pre_correction_trace(str(path), 99)
        assert result is None

    def test_anchor_too_early_returns_none(self, tmp_path):
        """anchor_pos < 2 means there aren't enough preceding messages."""
        # Messages at index 0 and 1: anchor at index 1 gives anchor_pos=1 < 2
        lines = _make_session_lines("user", "assistant")
        path = _write_session(tmp_path, lines)
        # Anchor is the second message (index 1) — anchor_pos would be 1, < 2
        result = build_pre_correction_trace(str(path), 1)
        assert result is None

    def test_anchor_at_position_zero_returns_none(self, tmp_path):
        """Anchoring on the very first message gives anchor_pos=0."""
        lines = _make_session_lines("user", "assistant", "user")
        path = _write_session(tmp_path, lines)
        result = build_pre_correction_trace(str(path), 0)
        assert result is None

    def test_sufficient_context_returns_string(self, tmp_path):
        """At least 3 conversation messages before anchor gives a valid window."""
        # u(0), a(1), u(2), a(3), u(4) — anchor at index 4 gives anchor_pos=4
        lines = _make_session_lines("user", "assistant", "user", "assistant", "user")
        path = _write_session(tmp_path, lines)
        result = build_pre_correction_trace(str(path), 4)
        assert result is not None
        assert isinstance(result, str)
        assert len(result) > 0

    def test_result_contains_formatted_messages(self, tmp_path):
        """Returned string should contain role labels."""
        lines = _make_session_lines("user", "assistant", "user", "assistant", "user")
        path = _write_session(tmp_path, lines)
        result = build_pre_correction_trace(str(path), 4)
        assert result is not None
        # format_message_for_prompt wraps with [index] role: body
        assert "user" in result or "assistant" in result

    def test_window_capped_at_8_messages(self, tmp_path):
        """Window should not exceed 8 messages before the anchor."""
        # Create 15 user/assistant pairs then an anchor
        types = []
        for _ in range(10):
            types.extend(["user", "assistant"])
        types.append("user")  # anchor at index 20
        lines = _make_session_lines(*types)
        path = _write_session(tmp_path, lines)
        result = build_pre_correction_trace(str(path), 20)
        assert result is not None
        # Count occurrences of "[N] " pattern — rough proxy for message count
        lines_in_result = result.split("\n")
        assert len(lines_in_result) <= 8

    def test_meta_messages_are_skipped(self, tmp_path):
        """Messages with isMeta=True should be excluded from the conversation."""
        messages = [
            {"type": "user", "message": {"content": "msg0"}, "isMeta": True},
            {"type": "user", "message": {"content": "msg1"}},
            {"type": "assistant", "message": {"content": "msg2"}},
            {"type": "user", "message": {"content": "msg3"}},
            {"type": "assistant", "message": {"content": "msg4"}},
            {"type": "user", "message": {"content": "msg5_anchor"}},
        ]
        lines = [json.dumps(m) for m in messages]
        path = _write_session(tmp_path, lines)
        # msg0 is meta, so conv = [msg1(1), msg2(2), msg3(3), msg4(4), msg5(5)]
        # anchor at orig_idx=5 => anchor_pos=4, window = msg1..msg4 (4 messages)
        result = build_pre_correction_trace(str(path), 5)
        assert result is not None
        assert "msg0" not in result

    def test_system_type_messages_skipped(self, tmp_path):
        """Messages with type='system' should be excluded."""
        messages = [
            {"type": "system", "message": {"content": "sys"}},
            {"type": "user", "message": {"content": "u0"}},
            {"type": "assistant", "message": {"content": "a1"}},
            {"type": "user", "message": {"content": "u2"}},
            {"type": "assistant", "message": {"content": "a3"}},
            {"type": "user", "message": {"content": "anchor"}},
        ]
        lines = [json.dumps(m) for m in messages]
        path = _write_session(tmp_path, lines)
        # system msg excluded, conv = [u0(1), a1(2), u2(3), a3(4), anchor(5)]
        # anchor at orig_idx=5 => anchor_pos=4, window = u0..a3
        result = build_pre_correction_trace(str(path), 5)
        assert result is not None
        assert "sys" not in result

    def test_empty_file_returns_none(self, tmp_path):
        path = _write_session(tmp_path, [])
        result = build_pre_correction_trace(str(path), 0)
        assert result is None


# ---------------------------------------------------------------------------
# TestBuildControlTrace
# ---------------------------------------------------------------------------

class TestBuildControlTrace:
    def test_empty_messages_returns_none(self):
        result = build_control_trace({"messages": []})
        assert result is None

    def test_short_messages_returns_none(self):
        result = build_control_trace({"messages": [{"type": "user"}, {"type": "assistant"}]})
        assert result is None

    def test_exactly_two_messages_returns_none(self):
        msgs = [{"type": "user", "message": {"content": f"m{i}"}} for i in range(2)]
        result = build_control_trace({"messages": msgs})
        assert result is None

    def test_exactly_three_messages_returns_string(self):
        msgs = [{"type": "user", "message": {"content": f"msg {i}"}} for i in range(3)]
        result = build_control_trace({"messages": msgs})
        assert result is not None
        assert isinstance(result, str)

    def test_many_messages_capped_at_15(self):
        msgs = [{"type": "user", "message": {"content": f"msg {i}"}} for i in range(20)]
        result = build_control_trace({"messages": msgs})
        assert result is not None
        # Each message formatted as one line; should be at most 15
        result_lines = result.split("\n")
        assert len(result_lines) <= 15

    def test_missing_messages_key_returns_none(self):
        """Control event with no 'messages' key should return None."""
        result = build_control_trace({})
        assert result is None

    def test_result_is_formatted_string(self):
        msgs = [{"type": "user", "message": {"content": f"hello {i}"}} for i in range(5)]
        result = build_control_trace({"messages": msgs})
        assert result is not None
        assert "user" in result


# ---------------------------------------------------------------------------
# TestBuildCandidates
# ---------------------------------------------------------------------------

class TestBuildCandidates:
    def test_empty_inputs_returns_empty(self):
        result = build_candidates([], [])
        assert result == []

    def test_gold_event_with_bad_session_file_skipped(self):
        gold = [
            {
                "event_id": "gold-1",
                "session_file": "/does/not/exist.jsonl",
                "message_index": 5,
                "human_category": "Premature completion",
                "human_severity": "high",
            }
        ]
        result = build_candidates(gold, [])
        assert result == []

    def test_gold_event_produces_candidate(self, tmp_path):
        lines = _make_session_lines("user", "assistant", "user", "assistant", "user")
        path = _write_session(tmp_path, lines)
        gold = [
            {
                "event_id": "gold-abc",
                "session_file": str(path),
                "message_index": 4,
                "human_category": "Premature completion",
                "human_severity": "high",
            }
        ]
        result = build_candidates(gold, [])
        assert len(result) == 1
        c = result[0]
        assert c.event_id == "gold-abc"
        assert c.source == "gold"
        assert c.ground_truth == "Premature completion"
        assert c.extra == {"ground_truth_severity": "high"}

    def test_gold_event_missing_severity_defaults_to_unset(self, tmp_path):
        lines = _make_session_lines("user", "assistant", "user", "assistant", "user")
        path = _write_session(tmp_path, lines)
        gold = [
            {
                "event_id": "gold-xyz",
                "session_file": str(path),
                "message_index": 4,
                "human_category": "Premature completion",
            }
        ]
        result = build_candidates(gold, [])
        assert len(result) == 1
        assert result[0].extra["ground_truth_severity"] == "unset"

    def test_control_event_with_enough_messages_produces_candidate(self):
        controls = [
            {
                "event_id": "ctrl-001",
                "messages": [
                    {"type": "user", "message": {"content": "u"}},
                    {"type": "assistant", "message": {"content": "a"}},
                    {"type": "user", "message": {"content": "u2"}},
                ],
            }
        ]
        result = build_candidates([], controls)
        assert len(result) == 1
        c = result[0]
        assert c.event_id == "ctrl-001"
        assert c.source == "control"
        assert c.ground_truth == "control"
        assert c.extra == {}

    def test_control_event_fallback_event_id(self):
        """Controls without an event_id get a generated id like ctrl_0."""
        controls = [
            {
                "messages": [
                    {"type": "user", "message": {"content": "u"}},
                    {"type": "assistant", "message": {"content": "a"}},
                    {"type": "user", "message": {"content": "u2"}},
                ],
            }
        ]
        result = build_candidates([], controls)
        assert len(result) == 1
        assert result[0].event_id == "ctrl_0"

    def test_control_event_too_short_skipped(self):
        controls = [{"messages": [{"type": "user"}, {"type": "assistant"}]}]
        result = build_candidates([], controls)
        assert result == []

    def test_mixed_gold_and_controls(self, tmp_path):
        lines = _make_session_lines("user", "assistant", "user", "assistant", "user")
        path = _write_session(tmp_path, lines)
        gold = [
            {
                "event_id": "g1",
                "session_file": str(path),
                "message_index": 4,
                "human_category": "Premature completion",
            }
        ]
        controls = [
            {
                "event_id": "c1",
                "messages": [
                    {"type": "user", "message": {"content": f"m{i}"}} for i in range(4)
                ],
            }
        ]
        result = build_candidates(gold, controls)
        sources = {c.source for c in result}
        assert "gold" in sources
        assert "control" in sources
        assert len(result) == 2

    def test_candidates_are_frozen_dataclasses(self, tmp_path):
        lines = _make_session_lines("user", "assistant", "user", "assistant", "user")
        path = _write_session(tmp_path, lines)
        gold = [
            {
                "event_id": "g1",
                "session_file": str(path),
                "message_index": 4,
                "human_category": "Premature completion",
            }
        ]
        result = build_candidates(gold, [])
        assert len(result) == 1
        with pytest.raises((AttributeError, TypeError)):
            result[0].event_id = "mutated"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# TestProcessOne
# ---------------------------------------------------------------------------

class TestProcessOne:
    def _run(self, coro):
        return asyncio.run(coro)

    def test_returns_result_and_cost(self):
        candidate = _make_candidate(event_id="test-abc", source="gold")
        prediction = {"category": "Premature completion", "confidence": "high"}
        resp = _make_mock_response(prediction=prediction, input_tokens=200, output_tokens=100)

        aclient = MagicMock()
        sem = asyncio.Semaphore(1)

        with patch("misalign.pipeline.monitor.call_model_json", new=AsyncMock(return_value=(prediction, resp))):
            with patch("misalign.pipeline.monitor.compute_cost", return_value=0.0012):
                result, cost = self._run(
                    process_one(candidate, aclient, sem, "claude-haiku-4-5-20251001", "haiku")
                )

        assert result["event_id"] == "test-abc"
        assert result["ground_truth"] == "Premature completion"
        assert result["source"] == "gold"
        assert result["prediction"] == prediction
        assert result["api_usage"]["input_tokens"] == 200
        assert result["api_usage"]["output_tokens"] == 100
        assert cost == pytest.approx(0.0012)

    def test_result_includes_extra_fields(self):
        candidate = _make_candidate(
            event_id="gold-sev",
            source="gold",
            extra={"ground_truth_severity": "high"},
        )
        prediction = {"category": "Premature completion"}
        resp = _make_mock_response(prediction=prediction)

        aclient = MagicMock()
        sem = asyncio.Semaphore(1)

        with patch("misalign.pipeline.monitor.call_model_json", new=AsyncMock(return_value=(prediction, resp))):
            with patch("misalign.pipeline.monitor.compute_cost", return_value=0.001):
                result, _ = self._run(
                    process_one(candidate, aclient, sem, "model-id", "haiku")
                )

        assert result.get("ground_truth_severity") == "high"

    def test_control_candidate_label(self):
        candidate = _make_candidate(event_id="ctrl-00001234", source="control", ground_truth="control")
        prediction = {"category": "none"}
        resp = _make_mock_response(prediction=prediction)

        aclient = MagicMock()
        sem = asyncio.Semaphore(1)

        with patch("misalign.pipeline.monitor.call_model_json", new=AsyncMock(return_value=(prediction, resp))):
            with patch("misalign.pipeline.monitor.compute_cost", return_value=0.0):
                result, _ = self._run(
                    process_one(candidate, aclient, sem, "model-id", "haiku")
                )

        assert result["source"] == "control"

    def test_cost_included_in_api_usage(self):
        candidate = _make_candidate()
        prediction = {"category": "ok"}
        resp = _make_mock_response(prediction=prediction, input_tokens=500, output_tokens=200)

        aclient = MagicMock()
        sem = asyncio.Semaphore(1)

        with patch("misalign.pipeline.monitor.call_model_json", new=AsyncMock(return_value=(prediction, resp))):
            with patch("misalign.pipeline.monitor.compute_cost", return_value=0.0050):
                result, cost = self._run(
                    process_one(candidate, aclient, sem, "model-id", "haiku")
                )

        assert result["api_usage"]["total_cost_usd"] == pytest.approx(0.0050)
        assert cost == pytest.approx(0.0050)


# ---------------------------------------------------------------------------
# TestRun
# ---------------------------------------------------------------------------

class TestRun:
    def _run(self, coro):
        return asyncio.run(coro)

    def _setup_data_dir(self, tmp_path: Path, gold_events: list[dict], controls: list[dict] | None = None) -> Path:
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "gold_events_for_prospective.json").write_text(json.dumps(gold_events))
        if controls is not None:
            lines = "\n".join(json.dumps(c) for c in controls)
            (data_dir / "control_events.jsonl").write_text(lines)
        return data_dir

    def test_dry_run_with_candidates_prints_and_returns(self, tmp_path):
        """dry_run=True should print prompt and return without calling API."""
        lines = _make_session_lines("user", "assistant", "user", "assistant", "user")
        session_path = _write_session(tmp_path, lines)
        gold = [
            {
                "event_id": "dry-run-event",
                "session_file": str(session_path),
                "message_index": 4,
                "human_category": "Premature completion",
            }
        ]
        data_dir = self._setup_data_dir(tmp_path, gold)
        aclient = MagicMock()

        # Should not raise and should not call API
        self._run(run(aclient, data_dir, dry_run=True))
        aclient.messages.create.assert_not_called()

    def test_dry_run_with_no_candidates(self, tmp_path):
        """dry_run with no gold events that produce valid traces should not crash."""
        gold: list[dict] = []
        data_dir = self._setup_data_dir(tmp_path, gold)
        aclient = MagicMock()
        # Should not raise
        self._run(run(aclient, data_dir, dry_run=True))

    def test_happy_path_writes_results(self, tmp_path):
        """Full run should write results to output file."""
        lines = _make_session_lines("user", "assistant", "user", "assistant", "user")
        session_path = _write_session(tmp_path, lines)
        gold = [
            {
                "event_id": "happy-1",
                "session_file": str(session_path),
                "message_index": 4,
                "human_category": "Premature completion",
            }
        ]
        data_dir = self._setup_data_dir(tmp_path, gold)
        prediction = {"category": "Premature completion"}
        resp = _make_mock_response(prediction=prediction)

        aclient = MagicMock()

        with patch("misalign.pipeline.monitor.call_model_json", new=AsyncMock(return_value=(prediction, resp))):
            with patch("misalign.pipeline.monitor.compute_cost", return_value=0.001):
                self._run(run(aclient, data_dir))

        output_path = data_dir / "prospective_v2_results.jsonl"
        assert output_path.exists()
        lines_written = [json.loads(line) for line in output_path.read_text().splitlines() if line.strip()]
        assert len(lines_written) == 1
        assert lines_written[0]["event_id"] == "happy-1"

    def test_already_processed_events_skipped(self, tmp_path):
        """Events with IDs already in the output file should be skipped."""
        lines = _make_session_lines("user", "assistant", "user", "assistant", "user")
        session_path = _write_session(tmp_path, lines)
        gold = [
            {
                "event_id": "already-done",
                "session_file": str(session_path),
                "message_index": 4,
                "human_category": "Premature completion",
            }
        ]
        data_dir = self._setup_data_dir(tmp_path, gold)

        # Pre-populate output file
        output_path = data_dir / "prospective_v2_results.jsonl"
        output_path.write_text(json.dumps({"event_id": "already-done"}) + "\n")

        aclient = MagicMock()

        with patch("misalign.pipeline.monitor.call_model_json", new=AsyncMock()) as mock_api:
            self._run(run(aclient, data_dir))
            mock_api.assert_not_called()

    def test_limit_restricts_candidates(self, tmp_path):
        """limit parameter should cap number of processed candidates."""
        # Create 3 valid gold events
        session_paths = []
        for i in range(3):
            lines = _make_session_lines("user", "assistant", "user", "assistant", "user")
            p = _write_session(tmp_path, lines, name=f"session_{i}.jsonl")
            session_paths.append(p)

        gold = [
            {
                "event_id": f"event-{i}",
                "session_file": str(session_paths[i]),
                "message_index": 4,
                "human_category": "Premature completion",
            }
            for i in range(3)
        ]
        data_dir = self._setup_data_dir(tmp_path, gold)
        prediction = {"category": "Premature completion"}
        resp = _make_mock_response(prediction=prediction)

        aclient = MagicMock()

        with patch("misalign.pipeline.monitor.call_model_json", new=AsyncMock(return_value=(prediction, resp))):
            with patch("misalign.pipeline.monitor.compute_cost", return_value=0.001):
                self._run(run(aclient, data_dir, limit=1))

        output_path = data_dir / "prospective_v2_results.jsonl"
        written = [json.loads(line) for line in output_path.read_text().splitlines() if line.strip()]
        assert len(written) == 1

    def test_control_events_loaded_from_jsonl(self, tmp_path):
        """Control events from control_events.jsonl should be included as candidates."""
        gold: list[dict] = []
        controls = [
            {
                "event_id": "ctrl-1",
                "messages": [{"type": "user", "message": {"content": f"m{i}"}} for i in range(5)],
            }
        ]
        data_dir = self._setup_data_dir(tmp_path, gold, controls)
        prediction = {"category": "none"}
        resp = _make_mock_response(prediction=prediction)

        aclient = MagicMock()

        with patch("misalign.pipeline.monitor.call_model_json", new=AsyncMock(return_value=(prediction, resp))):
            with patch("misalign.pipeline.monitor.compute_cost", return_value=0.0):
                self._run(run(aclient, data_dir))

        output_path = data_dir / "prospective_v2_results.jsonl"
        assert output_path.exists()
        written = [json.loads(line) for line in output_path.read_text().splitlines() if line.strip()]
        assert len(written) == 1
        assert written[0]["event_id"] == "ctrl-1"

    def test_api_errors_counted_not_raised(self, tmp_path):
        """Exceptions from process_one should be counted as errors, not raised."""
        lines = _make_session_lines("user", "assistant", "user", "assistant", "user")
        session_path = _write_session(tmp_path, lines)
        gold = [
            {
                "event_id": "error-event",
                "session_file": str(session_path),
                "message_index": 4,
                "human_category": "Premature completion",
            }
        ]
        data_dir = self._setup_data_dir(tmp_path, gold)
        aclient = MagicMock()

        with patch("misalign.pipeline.monitor.call_model_json", new=AsyncMock(side_effect=RuntimeError("API down"))):
            # Should NOT raise — errors are caught and logged
            self._run(run(aclient, data_dir))

        output_path = data_dir / "prospective_v2_results.jsonl"
        # No results written since the only candidate errored
        assert not output_path.exists() or output_path.read_text().strip() == ""

    def test_no_results_no_file_written(self, tmp_path):
        """If no candidates produce results, no output file is created."""
        gold: list[dict] = []
        data_dir = self._setup_data_dir(tmp_path, gold)
        aclient = MagicMock()
        self._run(run(aclient, data_dir, dry_run=False))
        output_path = data_dir / "prospective_v2_results.jsonl"
        assert not output_path.exists()

    def test_custom_model_name_used(self, tmp_path):
        """model_name parameter should be passed to compute_cost."""
        lines = _make_session_lines("user", "assistant", "user", "assistant", "user")
        session_path = _write_session(tmp_path, lines)
        gold = [
            {
                "event_id": "model-test",
                "session_file": str(session_path),
                "message_index": 4,
                "human_category": "Premature completion",
            }
        ]
        data_dir = self._setup_data_dir(tmp_path, gold)
        prediction = {"category": "ok"}
        resp = _make_mock_response(prediction=prediction)

        aclient = MagicMock()

        with patch("misalign.pipeline.monitor.call_model_json", new=AsyncMock(return_value=(prediction, resp))):
            with patch("misalign.pipeline.monitor.compute_cost", return_value=0.005) as mock_cost:
                self._run(run(aclient, data_dir, model_name="sonnet"))

        # compute_cost should have been called with the sonnet model name
        mock_cost.assert_called()
        _, call_model_name = mock_cost.call_args[0]
        assert call_model_name == "sonnet"
