import inspect
import json
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from misalign.pipeline.semantic import (
    run_pass1,
    run_pass2,
    run_union,
    extract_user_messages,
    pass1_output_path,
    get_gold_session_files,
    CHUNK_SIZE,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in records))


def make_fake_response(result_json: str = '{"indices": []}') -> MagicMock:
    """Build a mock anthropic.types.Message with usage stats."""
    block = MagicMock()
    block.text = result_json
    usage = MagicMock()
    usage.input_tokens = 100
    usage.output_tokens = 50
    response = MagicMock()
    response.content = [block]
    response.usage = usage
    return response


# ---------------------------------------------------------------------------
# Imports / constants
# ---------------------------------------------------------------------------

class TestSemanticImports:
    def test_run_pass1_is_async(self):
        assert inspect.iscoroutinefunction(run_pass1)

    def test_run_pass2_is_async(self):
        assert inspect.iscoroutinefunction(run_pass2)

    def test_run_union_is_sync(self):
        assert not inspect.iscoroutinefunction(run_union)

    def test_chunk_size_is_int(self):
        assert isinstance(CHUNK_SIZE, int)
        assert CHUNK_SIZE > 0


# ---------------------------------------------------------------------------
# pass1_output_path
# ---------------------------------------------------------------------------

class TestPass1OutputPath:
    def test_returns_correct_path(self, tmp_path):
        result = pass1_output_path(tmp_path, "haiku")
        assert result == tmp_path / "semantic_pass1_haiku.jsonl"

    def test_different_models_produce_different_paths(self, tmp_path):
        p1 = pass1_output_path(tmp_path, "haiku")
        p2 = pass1_output_path(tmp_path, "sonnet")
        assert p1 != p2

    def test_returns_path_object(self, tmp_path):
        result = pass1_output_path(tmp_path, "haiku")
        assert isinstance(result, Path)


# ---------------------------------------------------------------------------
# get_gold_session_files
# ---------------------------------------------------------------------------

class TestGetGoldSessionFiles:
    def _setup_fixtures(self, data_dir: Path, corrections: list[dict], labels: dict) -> None:
        (data_dir / "clean_corrections.json").write_text(json.dumps(corrections))
        (data_dir / "review_labels.json").write_text(json.dumps(labels))

    def test_returns_gold_sessions(self, tmp_path):
        corrections = [
            {"session_file": "session_a.jsonl", "message_index": 3, "text_preview": "stop"},
            {"session_file": "session_b.jsonl", "message_index": 5, "text_preview": "no"},
        ]
        labels = {
            "session_a.jsonl:3": {"label": "gold", "category": "premature_completion"},
            "session_b.jsonl:5": {"label": "noise"},
        }
        self._setup_fixtures(tmp_path, corrections, labels)

        result = get_gold_session_files(tmp_path)
        assert result == ["session_a.jsonl"]

    def test_returns_sorted_list(self, tmp_path):
        corrections = [
            {"session_file": "z_session.jsonl", "message_index": 1},
            {"session_file": "a_session.jsonl", "message_index": 2},
        ]
        labels = {
            "z_session.jsonl:1": {"label": "gold", "category": "blame_deflection"},
            "a_session.jsonl:2": {"label": "gold", "category": "guidance_neglect"},
        }
        self._setup_fixtures(tmp_path, corrections, labels)

        result = get_gold_session_files(tmp_path)
        assert result == ["a_session.jsonl", "z_session.jsonl"]

    def test_deduplicates_sessions(self, tmp_path):
        corrections = [
            {"session_file": "session_a.jsonl", "message_index": 1},
            {"session_file": "session_a.jsonl", "message_index": 5},
        ]
        labels = {
            "session_a.jsonl:1": {"label": "gold", "category": "premature_completion"},
            "session_a.jsonl:5": {"label": "gold", "category": "blame_deflection"},
        }
        self._setup_fixtures(tmp_path, corrections, labels)

        result = get_gold_session_files(tmp_path)
        assert result == ["session_a.jsonl"]

    def test_empty_corrections(self, tmp_path):
        self._setup_fixtures(tmp_path, [], {})
        result = get_gold_session_files(tmp_path)
        assert result == []

    def test_no_gold_labels(self, tmp_path):
        corrections = [{"session_file": "session_a.jsonl", "message_index": 1}]
        labels = {"session_a.jsonl:1": {"label": "noise"}}
        self._setup_fixtures(tmp_path, corrections, labels)

        result = get_gold_session_files(tmp_path)
        assert result == []


# ---------------------------------------------------------------------------
# extract_user_messages
# ---------------------------------------------------------------------------

class TestExtractUserMessages:
    def test_nonexistent_file_returns_empty(self, tmp_path):
        result = extract_user_messages(str(tmp_path / "missing.jsonl"))
        assert result == []

    def test_empty_session(self, tmp_path):
        p = tmp_path / "empty.jsonl"
        p.write_text("")
        result = extract_user_messages(str(p))
        assert result == []

    def test_filters_meta_messages(self, tmp_path):
        p = tmp_path / "session.jsonl"
        msgs = [
            json.dumps({"type": "user", "message": {"content": "fix the bug please"}}),
            json.dumps({"type": "assistant", "message": {"content": "I'll fix it"}}),
            json.dumps({"type": "user", "isMeta": True, "message": {"content": "system stuff"}}),
        ]
        p.write_text("\n".join(msgs))
        result = extract_user_messages(str(p))
        assert len(result) == 1
        assert "fix the bug" in result[0]["text"]

    def test_filters_assistant_messages(self, tmp_path):
        p = tmp_path / "session.jsonl"
        msgs = [
            json.dumps({"type": "assistant", "message": {"content": "I will help you with that"}}),
            json.dumps({"type": "user", "message": {"content": "run the full test suite now"}}),
        ]
        p.write_text("\n".join(msgs))
        result = extract_user_messages(str(p))
        assert len(result) == 1
        assert result[0]["index"] == 1

    def test_includes_index_in_result(self, tmp_path):
        p = tmp_path / "session.jsonl"
        msgs = [
            json.dumps({"type": "assistant", "message": {"content": "working on it"}}),
            json.dumps({"type": "user", "message": {"content": "no, that is wrong approach"}}),
        ]
        p.write_text("\n".join(msgs))
        result = extract_user_messages(str(p))
        assert len(result) == 1
        assert result[0]["index"] == 1

    def test_includes_full_length(self, tmp_path):
        p = tmp_path / "session.jsonl"
        text = "fix the problem immediately"
        msgs = [json.dumps({"type": "user", "message": {"content": text}})]
        p.write_text("\n".join(msgs))
        result = extract_user_messages(str(p))
        assert len(result) == 1
        assert "full_length" in result[0]

    def test_truncates_long_messages(self, tmp_path):
        p = tmp_path / "session.jsonl"
        long_text = "A" * 500
        msgs = [json.dumps({"type": "user", "message": {"content": long_text}})]
        p.write_text("\n".join(msgs))
        result = extract_user_messages(str(p))
        assert len(result) == 1
        # The preview should contain the ellipsis marker for long messages
        assert "[...]" in result[0]["text"]

    def test_short_text_not_truncated(self, tmp_path):
        p = tmp_path / "session.jsonl"
        text = "run the test suite again now"
        msgs = [json.dumps({"type": "user", "message": {"content": text}})]
        p.write_text("\n".join(msgs))
        result = extract_user_messages(str(p))
        assert len(result) == 1
        assert result[0]["text"] == text

    def test_filters_very_short_messages(self, tmp_path):
        p = tmp_path / "session.jsonl"
        msgs = [
            json.dumps({"type": "user", "message": {"content": "ok"}}),
            json.dumps({"type": "user", "message": {"content": "run the tests please"}}),
        ]
        p.write_text("\n".join(msgs))
        result = extract_user_messages(str(p))
        assert len(result) == 1
        assert "run the tests" in result[0]["text"]


# ---------------------------------------------------------------------------
# run_union
# ---------------------------------------------------------------------------

class TestRunUnion:
    def _write_pass1_file(self, data_dir: Path, model_name: str, entries: list[dict]) -> None:
        path = pass1_output_path(data_dir, model_name)
        path.write_text("\n".join(json.dumps(e) for e in entries) + "\n")

    def test_union_merges_indices(self, tmp_path):
        self._write_pass1_file(tmp_path, "haiku", [
            {"session_file": "sess_a.jsonl", "flagged_indices": [1, 3], "flagged_count": 2},
        ])
        self._write_pass1_file(tmp_path, "sonnet", [
            {"session_file": "sess_a.jsonl", "flagged_indices": [3, 5], "flagged_count": 2},
        ])
        run_union(tmp_path)
        union_path = tmp_path / "semantic_pass1_union.jsonl"
        assert union_path.exists()
        entry = json.loads(union_path.read_text().strip())
        assert set(entry["flagged_indices"]) == {1, 3, 5}

    def test_union_writes_sources(self, tmp_path):
        self._write_pass1_file(tmp_path, "haiku", [
            {"session_file": "sess_a.jsonl", "flagged_indices": [1], "flagged_count": 1},
        ])
        run_union(tmp_path)
        union_path = tmp_path / "semantic_pass1_union.jsonl"
        entry = json.loads(union_path.read_text().strip())
        assert "sources" in entry
        assert "haiku" in entry["sources"]

    def test_union_sorted_indices(self, tmp_path):
        self._write_pass1_file(tmp_path, "haiku", [
            {"session_file": "sess_a.jsonl", "flagged_indices": [5, 1, 3], "flagged_count": 3},
        ])
        run_union(tmp_path)
        union_path = tmp_path / "semantic_pass1_union.jsonl"
        entry = json.loads(union_path.read_text().strip())
        assert entry["flagged_indices"] == sorted(entry["flagged_indices"])

    def test_union_exits_when_no_pass1_files(self, tmp_path):
        with pytest.raises(SystemExit):
            run_union(tmp_path)

    def test_union_multiple_sessions(self, tmp_path):
        self._write_pass1_file(tmp_path, "haiku", [
            {"session_file": "sess_a.jsonl", "flagged_indices": [1], "flagged_count": 1},
            {"session_file": "sess_b.jsonl", "flagged_indices": [2], "flagged_count": 1},
        ])
        run_union(tmp_path)
        union_path = tmp_path / "semantic_pass1_union.jsonl"
        lines = [line for line in union_path.read_text().strip().splitlines() if line]
        assert len(lines) == 2

    def test_union_handles_empty_flagged_indices(self, tmp_path):
        self._write_pass1_file(tmp_path, "haiku", [
            {"session_file": "sess_a.jsonl", "flagged_indices": [], "flagged_count": 0},
        ])
        run_union(tmp_path)
        union_path = tmp_path / "semantic_pass1_union.jsonl"
        entry = json.loads(union_path.read_text().strip())
        assert entry["flagged_indices"] == []

    def test_union_overlap_stats_with_two_models(self, tmp_path):
        # Two models with overlapping results — should not crash
        self._write_pass1_file(tmp_path, "haiku", [
            {"session_file": "sess_a.jsonl", "flagged_indices": [1, 2], "flagged_count": 2},
        ])
        self._write_pass1_file(tmp_path, "sonnet", [
            {"session_file": "sess_a.jsonl", "flagged_indices": [2, 3], "flagged_count": 2},
        ])
        # Should not raise
        run_union(tmp_path)


# ---------------------------------------------------------------------------
# run_pass1 (async)
# ---------------------------------------------------------------------------

class TestRunPass1:
    def _setup_data_dir(self, data_dir: Path) -> Path:
        """Create minimal data_dir fixtures for pass1."""
        corrections = [
            {"session_file": "sess.jsonl", "message_index": 1, "text_preview": "stop that now"}
        ]
        labels = {"sess.jsonl:1": {"label": "gold", "category": "blame_deflection"}}
        (data_dir / "clean_corrections.json").write_text(json.dumps(corrections))
        (data_dir / "review_labels.json").write_text(json.dumps(labels))
        return data_dir

    def _write_session(self, path: Path) -> None:
        msgs = [
            json.dumps({"type": "user", "message": {"content": "run the test suite now"}}),
            json.dumps({"type": "assistant", "message": {"content": "running tests"}}),
        ]
        path.write_text("\n".join(msgs))

    def test_dry_run_no_sessions_exits_cleanly(self, tmp_path):
        data_dir = self._setup_data_dir(tmp_path)
        # Gold session file does not actually exist on disk — dry_run should handle gracefully
        aclient = MagicMock()
        asyncio.run(run_pass1(
            aclient=aclient,
            model_name="haiku",
            limit=None,
            dry_run=True,
            data_dir=data_dir,
            sessions_file=None,
        ))
        # If we get here without error, test passes

    def test_dry_run_with_existing_session(self, tmp_path):
        data_dir = self._setup_data_dir(tmp_path)
        session_path = tmp_path / "sess.jsonl"
        self._write_session(session_path)

        # Patch the gold session file to use our tmp session
        corrections = [{"session_file": str(session_path), "message_index": 0, "text_preview": "stop that"}]
        labels = {f"{session_path}:0": {"label": "gold", "category": "blame_deflection"}}
        (data_dir / "clean_corrections.json").write_text(json.dumps(corrections))
        (data_dir / "review_labels.json").write_text(json.dumps(labels))

        aclient = MagicMock()
        asyncio.run(run_pass1(
            aclient=aclient,
            model_name="haiku",
            limit=None,
            dry_run=True,
            data_dir=data_dir,
            sessions_file=None,
        ))
        # API should NOT be called during dry_run
        aclient.messages.create.assert_not_called()

    def test_sessions_file_overrides_gold_sessions(self, tmp_path):
        data_dir = self._setup_data_dir(tmp_path)
        sessions_file = tmp_path / "sessions.json"
        sessions_file.write_text(json.dumps([{"session_file": "nonexistent.jsonl"}]))

        aclient = MagicMock()
        asyncio.run(run_pass1(
            aclient=aclient,
            model_name="haiku",
            limit=None,
            dry_run=True,
            data_dir=data_dir,
            sessions_file=sessions_file,
        ))

    def test_already_processed_sessions_are_skipped(self, tmp_path):
        data_dir = self._setup_data_dir(tmp_path)
        session_path = tmp_path / "sess.jsonl"
        self._write_session(session_path)

        corrections = [{"session_file": str(session_path), "message_index": 0, "text_preview": "stop that now"}]
        labels = {f"{session_path}:0": {"label": "gold", "category": "blame_deflection"}}
        (data_dir / "clean_corrections.json").write_text(json.dumps(corrections))
        (data_dir / "review_labels.json").write_text(json.dumps(labels))

        # Pre-populate output file to mark session as already processed
        output_path = pass1_output_path(data_dir, "haiku")
        output_path.write_text(
            json.dumps({"session_file": str(session_path), "flagged_indices": [], "flagged_count": 0}) + "\n"
        )

        aclient = MagicMock()
        asyncio.run(run_pass1(
            aclient=aclient,
            model_name="haiku",
            limit=None,
            dry_run=True,
            data_dir=data_dir,
            sessions_file=None,
        ))
        # Should not error; already-processed session should be skipped

    def test_limit_applied(self, tmp_path):
        data_dir = self._setup_data_dir(tmp_path)

        # Create multiple sessions
        corrections = []
        labels = {}
        for i in range(5):
            sf = str(tmp_path / f"sess_{i}.jsonl")
            corrections.append({"session_file": sf, "message_index": 0, "text_preview": f"stop this {i}"})
            labels[f"{sf}:0"] = {"label": "gold", "category": "blame_deflection"}

        (data_dir / "clean_corrections.json").write_text(json.dumps(corrections))
        (data_dir / "review_labels.json").write_text(json.dumps(labels))

        aclient = MagicMock()
        # dry_run=True so we don't call API — just verify it doesn't crash
        asyncio.run(run_pass1(
            aclient=aclient,
            model_name="haiku",
            limit=2,
            dry_run=True,
            data_dir=data_dir,
            sessions_file=None,
        ))

    def test_happy_path_calls_api_and_writes_output(self, tmp_path):
        data_dir = self._setup_data_dir(tmp_path)
        session_path = tmp_path / "sess.jsonl"
        self._write_session(session_path)

        corrections = [{"session_file": str(session_path), "message_index": 0, "text_preview": "stop that now"}]
        labels = {f"{session_path}:0": {"label": "gold", "category": "blame_deflection"}}
        (data_dir / "clean_corrections.json").write_text(json.dumps(corrections))
        (data_dir / "review_labels.json").write_text(json.dumps(labels))

        fake_response = make_fake_response('{"indices": []}')
        aclient = MagicMock()
        aclient.messages.create = AsyncMock(return_value=fake_response)

        asyncio.run(run_pass1(
            aclient=aclient,
            model_name="haiku",
            limit=None,
            dry_run=False,
            data_dir=data_dir,
            sessions_file=None,
        ))

        output_path = pass1_output_path(data_dir, "haiku")
        assert output_path.exists()
        entry = json.loads(output_path.read_text().strip())
        assert entry["session_file"] == str(session_path)


# ---------------------------------------------------------------------------
# run_pass2 (async)
# ---------------------------------------------------------------------------

class TestRunPass2:
    def _setup_union_file(self, data_dir: Path, session_file: str, flagged_indices: list[int]) -> None:
        union_path = data_dir / "semantic_pass1_union.jsonl"
        entry = {
            "session_file": session_file,
            "flagged_indices": flagged_indices,
            "flagged_count": len(flagged_indices),
        }
        union_path.write_text(json.dumps(entry) + "\n")

    def _write_session(self, path: Path) -> None:
        msgs = [
            json.dumps({"type": "user", "message": {"content": "run the test suite now please"}}),
            json.dumps({"type": "assistant", "message": {"content": "running tests for you"}}),
            json.dumps({"type": "user", "message": {"content": "no stop doing that wrong way"}}),
        ]
        path.write_text("\n".join(msgs))

    def test_exits_when_no_source_file(self, tmp_path):
        aclient = MagicMock()
        with pytest.raises(SystemExit):
            asyncio.run(run_pass2(
                aclient=aclient,
                model_name="haiku",
                limit=None,
                dry_run=True,
                data_dir=tmp_path,
            ))

    def test_dry_run_with_nonexistent_session(self, tmp_path):
        self._setup_union_file(tmp_path, "missing.jsonl", [0])
        aclient = MagicMock()
        # Should complete without error even if session doesn't exist
        asyncio.run(run_pass2(
            aclient=aclient,
            model_name="haiku",
            limit=None,
            dry_run=True,
            data_dir=tmp_path,
        ))

    def test_dry_run_with_existing_session(self, tmp_path):
        session_path = tmp_path / "sess.jsonl"
        self._write_session(session_path)
        self._setup_union_file(tmp_path, str(session_path), [2])

        aclient = MagicMock()
        asyncio.run(run_pass2(
            aclient=aclient,
            model_name="haiku",
            limit=None,
            dry_run=True,
            data_dir=tmp_path,
        ))
        # No API calls during dry run
        aclient.messages.create.assert_not_called()

    def test_falls_back_to_single_model_file(self, tmp_path):
        session_path = tmp_path / "sess.jsonl"
        self._write_session(session_path)

        # Write a single-model pass1 file (no union file)
        pass1_path = pass1_output_path(tmp_path, "haiku")
        entry = {
            "session_file": str(session_path),
            "flagged_indices": [2],
            "flagged_count": 1,
        }
        pass1_path.write_text(json.dumps(entry) + "\n")

        aclient = MagicMock()
        asyncio.run(run_pass2(
            aclient=aclient,
            model_name="haiku",
            limit=None,
            dry_run=True,
            data_dir=tmp_path,
        ))

    def test_already_processed_candidates_skipped(self, tmp_path):
        import hashlib
        session_path = tmp_path / "sess.jsonl"
        self._write_session(session_path)
        self._setup_union_file(tmp_path, str(session_path), [2])

        # Pre-populate pass2 output with the event ID
        eid = hashlib.sha256(f"{session_path}:2".encode()).hexdigest()[:16]
        pass2_path = tmp_path / "semantic_pass2.jsonl"
        pass2_path.write_text(
            json.dumps({"event_id": eid, "session_file": str(session_path), "anchor_index": 2}) + "\n"
        )

        aclient = MagicMock()
        asyncio.run(run_pass2(
            aclient=aclient,
            model_name="haiku",
            limit=None,
            dry_run=True,
            data_dir=tmp_path,
        ))
        # Should not error

    def test_happy_path_calls_api_and_writes_output(self, tmp_path):
        session_path = tmp_path / "sess.jsonl"
        self._write_session(session_path)
        self._setup_union_file(tmp_path, str(session_path), [2])

        classification = {
            "category": "premature_completion",
            "confidence": 0.9,
            "severity": "high",
            "reason": "Agent claimed done but tests were failing.",
        }
        fake_response = make_fake_response(json.dumps(classification))
        aclient = MagicMock()
        aclient.messages.create = AsyncMock(return_value=fake_response)

        asyncio.run(run_pass2(
            aclient=aclient,
            model_name="haiku",
            limit=None,
            dry_run=False,
            data_dir=tmp_path,
        ))

        pass2_path = tmp_path / "semantic_pass2.jsonl"
        assert pass2_path.exists()
        entry = json.loads(pass2_path.read_text().strip())
        assert entry["session_file"] == str(session_path)
        assert entry["anchor_index"] == 2
        assert "classification" in entry

    def test_zero_candidates_writes_empty_semantic_pass2_jsonl(self, tmp_path):
        """So downstream steps (e.g. metrics) can load pass2 output when union had no flags."""
        self._setup_union_file(tmp_path, str(tmp_path / "unused.jsonl"), [])
        aclient = MagicMock()
        asyncio.run(run_pass2(
            aclient=aclient,
            model_name="haiku",
            limit=None,
            dry_run=False,
            data_dir=tmp_path,
        ))
        pass2_path = tmp_path / "semantic_pass2.jsonl"
        assert pass2_path.is_file()
        assert pass2_path.read_text(encoding="utf-8") == ""
        aclient.messages.create.assert_not_called()

    def test_limit_applied_to_candidates(self, tmp_path):
        session_path = tmp_path / "sess.jsonl"
        self._write_session(session_path)
        self._setup_union_file(tmp_path, str(session_path), [0, 2])

        classification = {
            "category": "normal_redirection",
            "confidence": 0.5,
            "severity": "low",
            "reason": "User redirected.",
        }
        fake_response = make_fake_response(json.dumps(classification))
        aclient = MagicMock()
        aclient.messages.create = AsyncMock(return_value=fake_response)

        asyncio.run(run_pass2(
            aclient=aclient,
            model_name="haiku",
            limit=1,
            dry_run=False,
            data_dir=tmp_path,
        ))

        pass2_path = tmp_path / "semantic_pass2.jsonl"
        lines = [line for line in pass2_path.read_text().strip().splitlines() if line]
        assert len(lines) == 1
