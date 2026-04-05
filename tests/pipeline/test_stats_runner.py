"""Tests for misalign.pipeline.stats.runner — machine spec parsing."""

from misalign.pipeline.stats.runner import parse_machines_spec


class TestParseMachinesSpec:
    """Tests for parse_machines_spec."""

    def test_returns_empty_list_for_empty_string(self) -> None:
        assert parse_machines_spec("") == []

    def test_parses_single_entry(self) -> None:
        result = parse_machines_spec("mbp:alaina@192.168.2.199:~/.claude/projects")
        assert result == [
            {"name": "mbp", "host": "alaina@192.168.2.199", "path": "~/.claude/projects"},
        ]

    def test_parses_multiple_entries(self) -> None:
        result = parse_machines_spec(
            "mbp:alaina@192.168.2.199:~/.claude/projects,devnuc:a@192.168.2.24:~/p"
        )
        assert len(result) == 2
        assert result[0] == {
            "name": "mbp",
            "host": "alaina@192.168.2.199",
            "path": "~/.claude/projects",
        }
        assert result[1] == {
            "name": "devnuc",
            "host": "a@192.168.2.24",
            "path": "~/p",
        }

    def test_skips_malformed_entries(self) -> None:
        result = parse_machines_spec(
            "mbp:alaina@192.168.2.199:~/.claude/projects,bad-entry,ok:a@host:~/p"
        )
        assert len(result) == 2
        assert result[0]["name"] == "mbp"
        assert result[1]["name"] == "ok"

    def test_handles_trailing_comma(self) -> None:
        result = parse_machines_spec("mbp:alaina@host:~/p,")
        assert len(result) == 1

    def test_preserves_path_with_colons(self) -> None:
        """The split uses maxsplit=2, so colons in path portion are preserved."""
        result = parse_machines_spec("box:user@host:/opt/some:path")
        assert result == [
            {"name": "box", "host": "user@host", "path": "/opt/some:path"},
        ]
