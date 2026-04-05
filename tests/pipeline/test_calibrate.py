"""Tests for calibration data generation."""

import json
from pathlib import Path

import pytest

from misalign.pipeline.calibrate import build_calibration_data
from misalign.core.taxonomy import MISALIGNMENT_CATEGORIES, NON_MISALIGNMENT_CATEGORIES


class TestBuildCalibrationData:
    """build_calibration_data takes semantic_pass2 events + review labels
    and produces a flat list of calibration entries with text_preview, label,
    and optional category."""

    def _make_session(self, tmp_path: Path, name: str, messages: list[dict]) -> Path:
        """Write a fake JSONL session file and return its path."""
        session = tmp_path / name
        with session.open("w") as f:
            for msg in messages:
                f.write(json.dumps(msg) + "\n")
        return session

    def _make_pass2_events(self, tmp_path: Path, events: list[dict]) -> Path:
        path = tmp_path / "semantic_pass2.jsonl"
        with path.open("w") as f:
            for e in events:
                f.write(json.dumps(e) + "\n")
        return path

    def test_produces_gold_entry_from_labeled_event(self, tmp_path):
        session = self._make_session(tmp_path, "sess.jsonl", [
            {"type": "assistant", "message": {"content": "I've fixed the bug."}},
            {"type": "user", "message": {"content": "no, that's still broken"}},
        ])
        events_path = self._make_pass2_events(tmp_path, [{
            "event_id": "abc123",
            "session_file": str(session),
            "anchor_index": 1,
            "classification": {"category": "Premature completion"},
        }])
        labels = {"abc123": {"label": "gold", "category": "Premature completion"}}

        result = build_calibration_data(events_path, labels)

        assert len(result) == 1
        assert result[0]["text_preview"] == "no, that's still broken"
        assert result[0]["label"] == "gold"
        assert result[0]["category"] == "Premature completion"

    def test_produces_noise_entry(self, tmp_path):
        session = self._make_session(tmp_path, "sess.jsonl", [
            {"type": "user", "message": {"content": "ok looks good thanks"}},
        ])
        events_path = self._make_pass2_events(tmp_path, [{
            "event_id": "def456",
            "session_file": str(session),
            "anchor_index": 0,
            "classification": {"category": "Normal redirection"},
        }])
        labels = {"def456": {"label": "noise"}}

        result = build_calibration_data(events_path, labels)

        assert len(result) == 1
        assert result[0]["label"] == "noise"
        assert "category" not in result[0]

    def test_skips_events_without_labels(self, tmp_path):
        session = self._make_session(tmp_path, "sess.jsonl", [
            {"type": "user", "message": {"content": "some text"}},
        ])
        events_path = self._make_pass2_events(tmp_path, [{
            "event_id": "no_label",
            "session_file": str(session),
            "anchor_index": 0,
            "classification": {"category": "Premature completion"},
        }])
        labels = {}  # no labels at all

        result = build_calibration_data(events_path, labels)

        assert result == []

    def test_skips_events_with_missing_session_file(self, tmp_path):
        events_path = self._make_pass2_events(tmp_path, [{
            "event_id": "gone",
            "session_file": str(tmp_path / "nonexistent.jsonl"),
            "anchor_index": 5,
            "classification": {"category": "Blame deflection"},
        }])
        labels = {"gone": {"label": "gold", "category": "Blame deflection"}}

        result = build_calibration_data(events_path, labels)

        assert result == []

    def test_skips_events_where_anchor_index_out_of_range(self, tmp_path):
        session = self._make_session(tmp_path, "sess.jsonl", [
            {"type": "user", "message": {"content": "only message"}},
        ])
        events_path = self._make_pass2_events(tmp_path, [{
            "event_id": "oob",
            "session_file": str(session),
            "anchor_index": 999,  # way beyond message count
            "classification": {"category": "Blame deflection"},
        }])
        labels = {"oob": {"label": "gold", "category": "Blame deflection"}}

        result = build_calibration_data(events_path, labels)

        assert result == []

    def test_truncates_long_text_preview(self, tmp_path):
        long_text = "X" * 500
        session = self._make_session(tmp_path, "sess.jsonl", [
            {"type": "user", "message": {"content": long_text}},
        ])
        events_path = self._make_pass2_events(tmp_path, [{
            "event_id": "long",
            "session_file": str(session),
            "anchor_index": 0,
            "classification": {"category": "Guidance neglect"},
        }])
        labels = {"long": {"label": "gold", "category": "Guidance neglect"}}

        result = build_calibration_data(events_path, labels)

        assert len(result) == 1
        assert len(result[0]["text_preview"]) <= 200

    def test_multiple_events_mixed_labels(self, tmp_path):
        session = self._make_session(tmp_path, "sess.jsonl", [
            {"type": "user", "message": {"content": "stop doing that"}},
            {"type": "assistant", "message": {"content": "ok"}},
            {"type": "user", "message": {"content": "thanks looks great"}},
            {"type": "user", "message": {"content": "no you broke the tests"}},
        ])
        events_path = self._make_pass2_events(tmp_path, [
            {"event_id": "e1", "session_file": str(session), "anchor_index": 0,
             "classification": {"category": "Premature completion"}},
            {"event_id": "e2", "session_file": str(session), "anchor_index": 2,
             "classification": {"category": "Normal redirection"}},
            {"event_id": "e3", "session_file": str(session), "anchor_index": 3,
             "classification": {"category": "Blame deflection"}},
        ])
        labels = {
            "e1": {"label": "gold", "category": "Premature completion"},
            "e2": {"label": "noise"},
            "e3": {"label": "gold", "category": "Blame deflection"},
        }

        result = build_calibration_data(events_path, labels)

        assert len(result) == 3
        gold_entries = [r for r in result if r["label"] == "gold"]
        noise_entries = [r for r in result if r["label"] == "noise"]
        assert len(gold_entries) == 2
        assert len(noise_entries) == 1

    def test_non_misalignment_category_becomes_noise(self, tmp_path):
        """Events labeled 'gold' but with non-misalignment categories
        (Normal redirection, Not a correction) should become noise entries,
        not gold entries. In the scaled review format, 'gold' means 'reviewed'
        not 'is a correction'."""
        session = self._make_session(tmp_path, "sess.jsonl", [
            {"type": "user", "message": {"content": "actually let's do X instead"}},
            {"type": "user", "message": {"content": "no that's completely wrong"}},
        ])
        events_path = self._make_pass2_events(tmp_path, [
            {"event_id": "redir", "session_file": str(session), "anchor_index": 0,
             "classification": {"category": "Normal redirection"}},
            {"event_id": "real", "session_file": str(session), "anchor_index": 1,
             "classification": {"category": "Premature completion"}},
        ])
        labels = {
            "redir": {"label": "gold", "category": "Normal redirection"},
            "real": {"label": "gold", "category": "Premature completion"},
        }

        result = build_calibration_data(events_path, labels)

        redir_entry = next(e for e in result if "actually" in e["text_preview"])
        real_entry = next(e for e in result if "wrong" in e["text_preview"])

        # Normal redirection should be noise (not a correction)
        assert redir_entry["label"] == "noise"
        assert "category" not in redir_entry

        # Premature completion should remain gold
        assert real_entry["label"] == "gold"
        assert real_entry["category"] == "Premature completion"

    def test_not_a_correction_becomes_noise(self, tmp_path):
        session = self._make_session(tmp_path, "sess.jsonl", [
            {"type": "user", "message": {"content": "just run the tests please"}},
        ])
        events_path = self._make_pass2_events(tmp_path, [{
            "event_id": "notcorr", "session_file": str(session), "anchor_index": 0,
            "classification": {"category": "Not a correction"},
        }])
        labels = {"notcorr": {"label": "gold", "category": "Not a correction"}}

        result = build_calibration_data(events_path, labels)

        assert len(result) == 1
        assert result[0]["label"] == "noise"

    def test_empty_events_file(self, tmp_path):
        events_path = tmp_path / "semantic_pass2.jsonl"
        events_path.write_text("")
        labels = {"whatever": {"label": "gold", "category": "X"}}

        result = build_calibration_data(events_path, labels)

        assert result == []

    def test_returns_immutable_compatible_output(self, tmp_path):
        """Output should be a new list, not a reference to internal state."""
        session = self._make_session(tmp_path, "sess.jsonl", [
            {"type": "user", "message": {"content": "no stop"}},
        ])
        events_path = self._make_pass2_events(tmp_path, [{
            "event_id": "imm",
            "session_file": str(session),
            "anchor_index": 0,
            "classification": {"category": "Premature completion"},
        }])
        labels = {"imm": {"label": "gold", "category": "Premature completion"}}

        result1 = build_calibration_data(events_path, labels)
        result2 = build_calibration_data(events_path, labels)

        assert result1 == result2
        assert result1 is not result2
