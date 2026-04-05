"""Tests for misalign.core.io — consolidated JSONL loading."""

import pytest

from misalign.core.io import load_jsonl


class TestLoadJsonl:
    def test_loads_valid_file(self, tmp_path):
        p = tmp_path / "data.jsonl"
        p.write_text('{"id": "a"}\n{"id": "b"}\n')
        result = load_jsonl(p)
        assert len(result) == 2
        assert result[0]["id"] == "a"

    def test_skips_blank_lines(self, tmp_path):
        p = tmp_path / "data.jsonl"
        p.write_text('{"id": "a"}\n\n{"id": "b"}\n')
        assert len(load_jsonl(p)) == 2

    def test_skips_malformed_lines(self, tmp_path):
        p = tmp_path / "data.jsonl"
        p.write_text('{"id": "a"}\nnot json\n{"id": "b"}\n')
        result = load_jsonl(p)
        assert len(result) == 2

    def test_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_jsonl(tmp_path / "missing.jsonl")

    def test_empty_file(self, tmp_path):
        p = tmp_path / "data.jsonl"
        p.write_text("")
        assert load_jsonl(p) == []
