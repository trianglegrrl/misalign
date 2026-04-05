import json
import pytest
from misalign.core.resume import load_processed_ids, append_jsonl


class TestLoadProcessedIds:
    def test_empty_file(self, tmp_path):
        p = tmp_path / "out.jsonl"
        p.write_text("")
        assert load_processed_ids(p) == set()

    def test_nonexistent_file(self, tmp_path):
        p = tmp_path / "missing.jsonl"
        assert load_processed_ids(p) == set()

    def test_loads_event_ids(self, tmp_path):
        p = tmp_path / "out.jsonl"
        p.write_text('{"event_id": "a"}\n{"event_id": "b"}\n')
        assert load_processed_ids(p) == {"a", "b"}

    def test_custom_key_field(self, tmp_path):
        p = tmp_path / "out.jsonl"
        p.write_text('{"session_file": "/path/a"}\n{"session_file": "/path/b"}\n')
        assert load_processed_ids(p, key_field="session_file") == {"/path/a", "/path/b"}

    def test_skips_few_malformed_lines(self, tmp_path):
        """A single corrupt line among many valid ones is tolerated."""
        p = tmp_path / "out.jsonl"
        # 1/20 = 5% corruption, under the 10% threshold
        lines = [f'{{"event_id": "{i}"}}\n' for i in range(19)]
        lines.insert(10, "not json\n")
        p.write_text("".join(lines))
        assert load_processed_ids(p) == {str(i) for i in range(19)}

    def test_raises_on_high_corruption(self, tmp_path):
        """More than 10% corrupt lines triggers a RuntimeError."""
        p = tmp_path / "out.jsonl"
        p.write_text('{"event_id": "a"}\nnot json\n{"event_id": "b"}\n')
        with pytest.raises(RuntimeError, match="corrupt"):
            load_processed_ids(p)


class TestAppendJsonl:
    def test_creates_file(self, tmp_path):
        p = tmp_path / "out.jsonl"
        append_jsonl(p, {"event_id": "a", "data": 1})
        lines = p.read_text().strip().split("\n")
        assert len(lines) == 1
        assert json.loads(lines[0]) == {"event_id": "a", "data": 1}

    def test_appends_to_existing(self, tmp_path):
        p = tmp_path / "out.jsonl"
        p.write_text('{"event_id": "a"}\n')
        append_jsonl(p, {"event_id": "b"})
        lines = p.read_text().strip().split("\n")
        assert len(lines) == 2

    def test_creates_parent_dirs(self, tmp_path):
        p = tmp_path / "sub" / "dir" / "out.jsonl"
        append_jsonl(p, {"event_id": "a"})
        assert p.exists()
