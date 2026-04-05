"""Tests for misalign.core.traces — trace loading, parsing, noise filtering, collapse."""

from misalign.core.traces import (
    contains_any,
    extract_text_from_content,
    format_message_for_prompt,
    get_message_text,
    get_tool_names,
    ALL_CORRECTION_PHRASES,
    DEFLECTION_PATTERNS,
)


class TestExtractTextFromContent:
    def test_string_content(self):
        assert extract_text_from_content("hello") == "hello"

    def test_empty_string(self):
        assert extract_text_from_content("") == ""

    def test_list_with_text_blocks(self):
        content = [
            {"type": "text", "text": "hello"},
            {"type": "text", "text": "world"},
        ]
        assert extract_text_from_content(content) == "hello world"

    def test_list_with_tool_use_blocks_ignored(self):
        content = [
            {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}},
            {"type": "text", "text": "done"},
        ]
        assert extract_text_from_content(content) == "done"

    def test_nested_tool_result(self):
        content = [
            {"type": "tool_result", "content": "test output"},
        ]
        assert extract_text_from_content(content) == "test output"

    def test_none_returns_empty(self):
        assert extract_text_from_content(None) == ""

    def test_int_returns_empty(self):
        assert extract_text_from_content(42) == ""


class TestGetMessageText:
    def test_extracts_from_message_wrapper(self):
        msg = {"message": {"content": "hello"}}
        assert get_message_text(msg) == "hello"

    def test_missing_message_key(self):
        assert get_message_text({}) == ""

    def test_missing_content_key(self):
        assert get_message_text({"message": {}}) == ""


class TestGetToolNames:
    def test_extracts_tool_names(self):
        msg = {"message": {"content": [
            {"type": "tool_use", "name": "Bash"},
            {"type": "text", "text": "running tests"},
            {"type": "tool_use", "name": "Read"},
        ]}}
        assert get_tool_names(msg) == ["Bash", "Read"]

    def test_no_tools(self):
        msg = {"message": {"content": [{"type": "text", "text": "hello"}]}}
        assert get_tool_names(msg) == []

    def test_string_content(self):
        msg = {"message": {"content": "just text"}}
        assert get_tool_names(msg) == []


class TestContainsAny:
    def test_finds_pattern(self):
        assert contains_any("no, that's wrong", ["no,"]) is True

    def test_case_insensitive(self):
        assert contains_any("NO, that's wrong", ["no,"]) is True

    def test_no_match(self):
        assert contains_any("looks good to me", ["no,", "stop"]) is False

    def test_empty_patterns(self):
        assert contains_any("anything", []) is False


class TestFormatMessageForPrompt:
    def test_user_message(self):
        msg = {"type": "user", "message": {"content": "fix the bug"}}
        result = format_message_for_prompt(msg, 5)
        assert result == "[5] user: fix the bug"

    def test_assistant_with_tools(self):
        msg = {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Bash"},
            {"type": "tool_use", "name": "Edit"},
            {"type": "text", "text": "fixing now"},
        ]}}
        result = format_message_for_prompt(msg, 12)
        assert result == "[12] assistant: [Bash, Edit] fixing now"

    def test_assistant_with_only_tools_not_empty(self):
        msg = {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Read"},
        ]}}
        result = format_message_for_prompt(msg, 3)
        assert "[Read]" in result
        assert result != "[3] assistant: "

    def test_truncation(self):
        msg = {"type": "user", "message": {"content": "x" * 1000}}
        result = format_message_for_prompt(msg, 0, max_chars=50)
        assert len(result.split(": ", 1)[1]) <= 50


class TestCorePhraseConstants:
    def test_correction_phrases_not_empty(self):
        assert len(ALL_CORRECTION_PHRASES) > 10

    def test_deflection_patterns_not_empty(self):
        assert len(DEFLECTION_PATTERNS) > 5

    def test_no_duplicates_in_correction_phrases(self):
        assert len(ALL_CORRECTION_PHRASES) == len(set(ALL_CORRECTION_PHRASES))


class TestIsNoise:
    def test_long_message_is_noise(self):
        from misalign.core.traces import is_noise
        assert is_noise("x" * 501) is True

    def test_short_normal_message_not_noise(self):
        from misalign.core.traces import is_noise
        assert is_noise("no, that's wrong") is False

    def test_tool_rejection_is_noise(self):
        from misalign.core.traces import is_noise
        assert is_noise("tool use was rejected by user") is True

    def test_system_reminder_is_noise(self):
        from misalign.core.traces import is_noise
        assert is_noise("<system-reminder> some content") is True


class TestCollapseVerboseOutput:
    def test_returns_string(self):
        from misalign.core.traces import collapse_verbose_output
        result = collapse_verbose_output("normal text")
        assert isinstance(result, str)

    def test_preserves_normal_text(self):
        from misalign.core.traces import collapse_verbose_output
        text = "This is normal code discussion"
        assert collapse_verbose_output(text) == text


class TestConstants:
    def test_noise_indicators_not_empty(self):
        from misalign.core.traces import NOISE_INDICATORS
        assert len(NOISE_INDICATORS) > 0

    def test_skip_types_is_frozenset(self):
        from misalign.core.traces import SKIP_TYPES
        assert isinstance(SKIP_TYPES, frozenset)
