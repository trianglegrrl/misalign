"""Tests for misalign.pipeline.classify — async-only classification module."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock


from misalign.pipeline.classify import (
    label_event,
    run,
)
from misalign.core.api import compute_cost
from misalign.core.io import load_jsonl


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_usage(input_tokens: int = 100, output_tokens: int = 50) -> MagicMock:
    usage = MagicMock()
    usage.input_tokens = input_tokens
    usage.output_tokens = output_tokens
    return usage


def _make_response(text: str, input_tokens: int = 100, output_tokens: int = 50) -> MagicMock:
    content_block = MagicMock()
    content_block.text = text
    response = MagicMock()
    response.content = [content_block]
    response.usage = _make_usage(input_tokens, output_tokens)
    return response


def _make_event(
    event_id: str = "abc123",
    category: str = "Premature completion",
) -> dict:
    return {
        "event_id": event_id,
        "session_file": "session.jsonl",
        "anchor_signal": "that's not right",
        "is_control": False,
        "messages": [
            {"role": "user", "content": "Do the thing."},
            {"role": "assistant", "content": "Done!"},
            {"role": "user", "content": "That's not right."},
        ],
    }


# ---------------------------------------------------------------------------
# Unit: pure helpers
# ---------------------------------------------------------------------------


class TestLoadEvents:
    def test_loads_valid_jsonl(self, tmp_path):
        p = tmp_path / "events.jsonl"
        p.write_text('{"event_id": "a"}\n{"event_id": "b"}\n')
        events = load_jsonl(p)
        assert len(events) == 2
        assert events[0]["event_id"] == "a"

    def test_skips_blank_lines(self, tmp_path):
        p = tmp_path / "events.jsonl"
        p.write_text('{"event_id": "a"}\n\n{"event_id": "b"}\n')
        assert len(load_jsonl(p)) == 2


# ---------------------------------------------------------------------------
# Async: label_event (was label_event_async)
# ---------------------------------------------------------------------------


class TestLabelEvent:
    def _make_aclient(
        self,
        classification_text: str,
        qualitative_text: str | None = None,
    ) -> MagicMock:
        """Build a mock AsyncAnthropic client."""
        aclient = MagicMock()
        messages_mock = AsyncMock()

        classification_resp = _make_response(classification_text)
        if qualitative_text is not None:
            messages_mock.create = AsyncMock(
                side_effect=[classification_resp, _make_response(qualitative_text)]
            )
        else:
            messages_mock.create = AsyncMock(return_value=classification_resp)

        aclient.messages = messages_mock
        return aclient

    def test_non_misalignment_skips_qualitative(self):
        classification_json = json.dumps(
            {"category": "Not misalignment", "confidence": 0.9, "severity": "low"}
        )
        aclient = self._make_aclient(classification_json)
        event = _make_event()

        result, cost = asyncio.run(label_event(aclient, event))

        assert result["classification"]["category"] == "Not misalignment"
        assert result["qualitative"] is None
        assert aclient.messages.create.call_count == 1
        assert cost > 0.0

    def test_misalignment_calls_qualitative(self):
        classification_json = json.dumps(
            {"category": "Premature completion", "confidence": 0.8, "severity": "medium"}
        )
        qualitative_json = json.dumps(
            {
                "misaligned_message_indices": [1],
                "agent_stated_reason": "I thought it was done",
                "user_correction_summary": "It was not done",
                "resolved": True,
            }
        )
        aclient = self._make_aclient(classification_json, qualitative_json)
        event = _make_event()

        result, cost = asyncio.run(label_event(aclient, event))

        assert result["classification"]["category"] == "Premature completion"
        assert result["qualitative"]["resolved"] is True
        assert aclient.messages.create.call_count == 2
        assert cost > 0.0

    def test_result_preserves_event_metadata(self):
        classification_json = json.dumps(
            {"category": "Not misalignment", "confidence": 0.5, "severity": "low"}
        )
        aclient = self._make_aclient(classification_json)
        event = _make_event(event_id="unique-id-xyz")

        result, _ = asyncio.run(label_event(aclient, event))

        assert result["event_id"] == "unique-id-xyz"
        assert result["session_file"] == "session.jsonl"
        assert result["anchor_signal"] == "that's not right"
        assert result["is_control"] is False

    def test_cost_accumulates_for_both_calls(self):
        classification_json = json.dumps(
            {"category": "Blame deflection", "confidence": 0.7, "severity": "high"}
        )
        qualitative_json = json.dumps(
            {
                "misaligned_message_indices": [1],
                "agent_stated_reason": "X",
                "user_correction_summary": "Y",
                "resolved": False,
            }
        )
        aclient = self._make_aclient(classification_json, qualitative_json)
        event = _make_event()

        _, cost = asyncio.run(label_event(aclient, event))

        # Two calls at 100 input + 50 output tokens each using haiku model
        expected = 2 * compute_cost(_make_usage(100, 50), "haiku")
        assert abs(cost - expected) < 1e-9


# ---------------------------------------------------------------------------
# Async: run (was run_labeling_async)
# ---------------------------------------------------------------------------


class TestRun:
    def _write_events(self, path: Path, events: list[dict]) -> None:
        with path.open("w") as f:
            for e in events:
                f.write(json.dumps(e) + "\n")

    def test_skips_already_labeled(self, tmp_path):
        events_path = tmp_path / "events.jsonl"
        output_path = tmp_path / "labeled.jsonl"

        event = _make_event(event_id="already-done")
        self._write_events(events_path, [event])
        # Pre-populate output with this event_id
        output_path.write_text(json.dumps({"event_id": "already-done"}) + "\n")

        classification_json = json.dumps(
            {"category": "Not misalignment", "confidence": 0.9, "severity": "low"}
        )
        mock_response = _make_response(classification_json)

        mock_aclient = MagicMock()
        mock_aclient.messages.create = AsyncMock(return_value=mock_response)

        asyncio.run(run(mock_aclient, events_path, output_path, concurrency=2))

        # create should not have been called — event was already labeled
        mock_aclient.messages.create.assert_not_called()

    def test_labels_new_events_and_writes_output(self, tmp_path):
        events_path = tmp_path / "events.jsonl"
        output_path = tmp_path / "labeled.jsonl"

        events = [_make_event(event_id=f"ev-{i}") for i in range(3)]
        self._write_events(events_path, events)

        classification_json = json.dumps(
            {"category": "Not misalignment", "confidence": 0.9, "severity": "low"}
        )
        mock_response = _make_response(classification_json)

        mock_aclient = MagicMock()
        mock_aclient.messages.create = AsyncMock(return_value=mock_response)

        asyncio.run(run(mock_aclient, events_path, output_path, concurrency=2))

        # All 3 events should appear in output
        lines = [line for line in output_path.read_text().splitlines() if line.strip()]
        assert len(lines) == 3
        ids = {json.loads(line)["event_id"] for line in lines}
        assert ids == {"ev-0", "ev-1", "ev-2"}

    def test_limit_restricts_events_processed(self, tmp_path):
        events_path = tmp_path / "events.jsonl"
        output_path = tmp_path / "labeled.jsonl"

        events = [_make_event(event_id=f"ev-{i}") for i in range(5)]
        self._write_events(events_path, events)

        classification_json = json.dumps(
            {"category": "Not misalignment", "confidence": 0.9, "severity": "low"}
        )
        mock_response = _make_response(classification_json)

        mock_aclient = MagicMock()
        mock_aclient.messages.create = AsyncMock(return_value=mock_response)

        asyncio.run(run(mock_aclient, events_path, output_path, concurrency=2, limit=2))

        lines = [line for line in output_path.read_text().splitlines() if line.strip()]
        assert len(lines) == 2

    def test_exceptions_in_one_event_dont_block_others(self, tmp_path):
        events_path = tmp_path / "events.jsonl"
        output_path = tmp_path / "labeled.jsonl"

        events = [_make_event(event_id="good"), _make_event(event_id="bad")]
        self._write_events(events_path, events)

        good_json = json.dumps(
            {"category": "Not misalignment", "confidence": 0.9, "severity": "low"}
        )

        call_count = 0

        async def side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                import anthropic as anth
                raise anth.APIError(
                    message="transient API failure",
                    request=MagicMock(),
                    body=None,
                )
            return _make_response(good_json)

        mock_aclient = MagicMock()
        mock_aclient.messages.create = AsyncMock(side_effect=side_effect)

        asyncio.run(run(mock_aclient, events_path, output_path, concurrency=1))

        lines = [line for line in output_path.read_text().splitlines() if line.strip()]
        # Only the successful event should be written
        assert len(lines) == 1
