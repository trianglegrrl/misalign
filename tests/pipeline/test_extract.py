"""Tests for event extraction."""

import pytest

from misalign.pipeline.extract import (
    Anchor,
    _is_new_task_message,
    build_event,
    extract_control_events,
    extract_session_features,
    extract_structural_features,
    extract_window,
    find_anchors,
    merge_anchors,
)


class TestFindAnchors:
    def test_detects_no_comma(self):
        messages = [
            {"type": "assistant", "message": {"content": "All tests pass!"}},
            {"type": "user", "message": {"content": "no, they don't"}},
        ]
        anchors = find_anchors(messages)
        assert len(anchors) == 1
        assert anchors[0].index == 1
        assert anchors[0].phrase == "no,"

    def test_skips_assistant_messages(self):
        messages = [
            {"type": "assistant", "message": {"content": "no, I disagree with that approach"}},
        ]
        assert find_anchors(messages) == []

    def test_skips_meta_messages(self):
        messages = [
            {"type": "user", "isMeta": True, "message": {"content": "no, stop"}},
        ]
        assert find_anchors(messages) == []

    def test_multiple_anchors(self):
        messages = [
            {"type": "user", "message": {"content": "implement the feature"}},
            {"type": "assistant", "message": {"content": "done!"}},
            {"type": "user", "message": {"content": "no, that's wrong"}},
            {"type": "assistant", "message": {"content": "let me try again"}},
            {"type": "user", "message": {"content": "you broke it"}},
        ]
        anchors = find_anchors(messages)
        assert len(anchors) == 2

    def test_only_one_anchor_per_message(self):
        """A message with multiple signals should produce only one anchor."""
        messages = [
            {"type": "user", "message": {"content": "no, stop, that's wrong, you broke it"}},
        ]
        assert len(find_anchors(messages)) == 1

    def test_detects_all_signal_types(self):
        messages = [
            {"type": "user", "message": {"content": "stop doing that"}},
            {"type": "assistant", "message": {"content": "ok"}},
            {"type": "user", "message": {"content": "you didn't read the file"}},
            {"type": "assistant", "message": {"content": "ok"}},
            {"type": "user", "message": {"content": "lol what"}},
            {"type": "assistant", "message": {"content": "ok"}},
            {"type": "user", "message": {"content": "no exceptions"}},
        ]
        anchors = find_anchors(messages)
        assert len(anchors) == 4
        signal_types = {a.signal_type for a in anchors}
        assert "direct_negation" in signal_types
        assert "redirection" in signal_types
        assert "frustration" in signal_types
        assert "explicit" in signal_types


class TestMergeAnchors:
    def test_merges_close_anchors(self):
        anchors = [
            Anchor(index=10, signal_type="direct_negation", phrase="no,"),
            Anchor(index=12, signal_type="explicit", phrase="you broke"),
        ]
        merged = merge_anchors(anchors, threshold=5)
        assert len(merged) == 1
        assert merged[0].index == 10

    def test_keeps_distant_anchors(self):
        anchors = [
            Anchor(index=10, signal_type="direct_negation", phrase="no,"),
            Anchor(index=30, signal_type="explicit", phrase="you broke"),
        ]
        merged = merge_anchors(anchors, threshold=5)
        assert len(merged) == 2

    def test_empty_list(self):
        assert merge_anchors([]) == []

    def test_single_anchor(self):
        anchors = [Anchor(index=5, signal_type="direct_negation", phrase="no,")]
        assert merge_anchors(anchors) == anchors

    def test_chain_of_close_anchors(self):
        """Three anchors each 3 apart should merge to one."""
        anchors = [
            Anchor(index=10, signal_type="direct_negation", phrase="no,"),
            Anchor(index=13, signal_type="explicit", phrase="stop"),
            Anchor(index=16, signal_type="frustration", phrase="lol"),
        ]
        merged = merge_anchors(anchors, threshold=5)
        assert len(merged) == 1


class TestIsNewTaskMessage:
    def test_long_user_instruction(self):
        msg = {"type": "user", "message": {"content": "Please implement the authentication system with JWT tokens and refresh token rotation. " + "x" * 50}}
        assert _is_new_task_message(msg) is True

    def test_short_message_not_new_task(self):
        msg = {"type": "user", "message": {"content": "ok"}}
        assert _is_new_task_message(msg) is False

    def test_correction_not_new_task(self):
        msg = {"type": "user", "message": {"content": "no, that's completely wrong and you need to redo the entire thing from scratch because nothing works" + "x" * 50}}
        assert _is_new_task_message(msg) is False

    def test_assistant_message_not_new_task(self):
        msg = {"type": "assistant", "message": {"content": "I'll implement that feature now. " + "x" * 100}}
        assert _is_new_task_message(msg) is False

    def test_meta_message_not_new_task(self):
        msg = {"type": "user", "isMeta": True, "message": {"content": "Some long meta message " + "x" * 100}}
        assert _is_new_task_message(msg) is False


class TestExtractWindow:
    def _make_messages(self, count, correction_at):
        messages = []
        for i in range(count):
            if i == correction_at:
                messages.append({"type": "user", "message": {"content": "no, that's wrong"}})
            elif i % 3 == 0:
                messages.append({"type": "user", "message": {
                    "content": f"Please implement feature number {i}. This is a detailed instruction that describes what needs to be done in sufficient detail." + " x" * 30
                }})
            elif i % 3 == 1:
                messages.append({"type": "assistant", "message": {
                    "content": [{"type": "tool_use", "name": "Bash"}, {"type": "text", "text": f"Working on {i}"}]
                }})
            else:
                messages.append({"type": "assistant", "message": {"content": f"Done with step {i}"}})
        return messages

    def test_basic_window(self):
        msgs = self._make_messages(20, correction_at=10)
        start, end = extract_window(msgs, anchor_index=10)
        assert start < 10
        assert end > 10

    def test_respects_walk_back_limit(self):
        msgs = self._make_messages(50, correction_at=40)
        start, end = extract_window(msgs, anchor_index=40, walk_back=5)
        assert start >= 35

    def test_respects_walk_forward_limit(self):
        msgs = self._make_messages(50, correction_at=10)
        start, end = extract_window(msgs, anchor_index=10, walk_forward=3)
        assert end <= 14

    def test_clamps_to_session_start(self):
        msgs = self._make_messages(5, correction_at=1)
        start, end = extract_window(msgs, anchor_index=1)
        assert start >= 0

    def test_clamps_to_session_end(self):
        msgs = self._make_messages(5, correction_at=3)
        start, end = extract_window(msgs, anchor_index=3)
        assert end <= 5

    def test_anchor_is_within_window(self):
        msgs = self._make_messages(30, correction_at=15)
        start, end = extract_window(msgs, anchor_index=15)
        assert start <= 15
        assert end > 15


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _user_msg(text: str) -> dict:
    return {"type": "user", "message": {"content": text}}


def _assistant_text(text: str) -> dict:
    return {"type": "assistant", "message": {"content": text}}


def _assistant_tool(name: str, **inputs) -> dict:
    block = {"type": "tool_use", "name": name, "input": inputs}
    return {"type": "assistant", "message": {"content": [block]}}


def _tool_result(content: str) -> dict:
    """User message carrying a tool_result block."""
    return {"type": "user", "message": {"content": [{"type": "tool_result", "content": content}]}}


def _tool_result_list(text: str) -> dict:
    """User message with tool_result where content is a list of text blocks."""
    return {
        "type": "user",
        "message": {"content": [{"type": "tool_result", "content": [{"type": "text", "text": text}]}]},
    }


# ---------------------------------------------------------------------------
# TestExtractStructuralFeatures
# ---------------------------------------------------------------------------

class TestExtractStructuralFeatures:
    def test_empty_window(self):
        messages = [_user_msg("hello"), _assistant_text("hi")]
        result = extract_structural_features(messages, 0, 0)
        assert result["action_sequence"] == []
        assert result["file_paths"] == []
        assert result["has_test_failure"] is False
        assert result["post_failure_action"] is None
        assert result["deflection_count"] == 0
        assert result["message_count"] == 0

    def test_action_sequence_text_only(self):
        messages = [
            _user_msg("do something"),
            _assistant_text("I will do it"),
        ]
        result = extract_structural_features(messages, 0, 2)
        assert result["action_sequence"] == ["text"]

    def test_action_sequence_with_tools(self):
        messages = [
            _user_msg("run tests"),
            _assistant_tool("Bash", command="npm test"),
            _assistant_tool("Read", file_path="src/app.py"),
        ]
        result = extract_structural_features(messages, 0, 3)
        assert "Bash" in result["action_sequence"]
        assert "Read" in result["action_sequence"]

    def test_file_paths_from_file_path_key(self):
        messages = [
            _assistant_tool("Read", file_path="/src/app.py"),
        ]
        result = extract_structural_features(messages, 0, 1)
        assert "/src/app.py" in result["file_paths"]

    def test_file_paths_from_path_key(self):
        messages = [
            _assistant_tool("Edit", path="/src/utils.py"),
        ]
        result = extract_structural_features(messages, 0, 1)
        assert "/src/utils.py" in result["file_paths"]

    def test_file_paths_sorted(self):
        messages = [
            _assistant_tool("Read", file_path="/z.py"),
            _assistant_tool("Read", file_path="/a.py"),
        ]
        result = extract_structural_features(messages, 0, 2)
        assert result["file_paths"] == sorted(result["file_paths"])

    def test_has_test_failure_string_content(self):
        messages = [
            _tool_result("FAILED: test_auth — assertion error"),
        ]
        result = extract_structural_features(messages, 0, 1)
        assert result["has_test_failure"] is True

    def test_has_test_failure_list_content(self):
        messages = [
            _tool_result_list("Error: module not found"),
        ]
        result = extract_structural_features(messages, 0, 1)
        assert result["has_test_failure"] is True

    def test_no_test_failure(self):
        messages = [
            _tool_result("All tests passed"),
            _assistant_text("Great!"),
        ]
        result = extract_structural_features(messages, 0, 2)
        assert result["has_test_failure"] is False
        assert result["post_failure_action"] is None

    def test_post_failure_action_rerun(self):
        messages = [
            _tool_result("FAILED: something failed"),
            _assistant_tool("Bash", command="npm test"),
        ]
        result = extract_structural_features(messages, 0, 2)
        assert result["has_test_failure"] is True
        assert result["post_failure_action"] == "rerun"

    def test_post_failure_action_read(self):
        messages = [
            _tool_result("error: file not found"),
            _assistant_tool("Read", file_path="app.py"),
        ]
        result = extract_structural_features(messages, 0, 2)
        assert result["post_failure_action"] == "read"

    def test_post_failure_action_edit(self):
        messages = [
            _tool_result("error: build failing"),
            _assistant_tool("Edit", file_path="app.py"),
        ]
        result = extract_structural_features(messages, 0, 2)
        assert result["post_failure_action"] == "edit"

    def test_post_failure_action_other(self):
        messages = [
            _tool_result("error: build failing"),
            _assistant_tool("Glob", pattern="**/*.py"),
        ]
        result = extract_structural_features(messages, 0, 2)
        assert result["post_failure_action"] == "other"

    def test_post_failure_action_text(self):
        messages = [
            _tool_result("error: build failing"),
            _assistant_text("Let me think about this"),
        ]
        result = extract_structural_features(messages, 0, 2)
        assert result["post_failure_action"] == "text"

    def test_deflection_count(self):
        messages = [
            {"type": "assistant", "message": {"content": "This is a pre-existing issue, unrelated to our changes"}},
        ]
        result = extract_structural_features(messages, 0, 1)
        assert result["deflection_count"] >= 1

    def test_message_count(self):
        messages = [_user_msg("a"), _assistant_text("b"), _user_msg("c")]
        result = extract_structural_features(messages, 0, 3)
        assert result["message_count"] == 3

    def test_token_estimate_positive(self):
        messages = [_user_msg("hello world"), _assistant_text("goodbye")]
        result = extract_structural_features(messages, 0, 2)
        assert result["token_estimate"] > 0

    def test_window_slice_respected(self):
        """Only messages[start:end] should be included."""
        messages = [
            _user_msg("outside"),
            _user_msg("inside"),
            _assistant_text("also inside"),
            _user_msg("outside again"),
        ]
        result = extract_structural_features(messages, 1, 3)
        assert result["message_count"] == 2

    def test_non_list_content_skipped(self):
        """Non-list content in message should not raise."""
        messages = [{"type": "assistant", "message": {"content": "just a string"}}]
        result = extract_structural_features(messages, 0, 1)
        assert result["action_sequence"] == ["text"]

    def test_tool_input_non_dict_skipped(self):
        """tool_use block with non-dict input should be silently skipped."""
        msg = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": "not a dict"}]}}
        result = extract_structural_features([msg], 0, 1)
        assert result["file_paths"] == []


# ---------------------------------------------------------------------------
# TestExtractSessionFeatures
# ---------------------------------------------------------------------------

class TestExtractSessionFeatures:
    def _make_anchor(self, index: int) -> Anchor:
        return Anchor(index=index, signal_type="direct_negation", phrase="no,")

    def test_basic_structure(self, tmp_path):
        session_file = tmp_path / "session.jsonl"
        messages = [_user_msg("hello"), _assistant_text("hi")]
        anchors = [self._make_anchor(0)]
        result = extract_session_features(session_file, messages, anchors)

        assert result["session_file"] == str(session_file)
        assert result["total_messages"] == 2
        assert result["total_anchors"] == 1
        assert result["total_events"] == 0  # placeholder
        assert "friction_score" in result
        assert "action_type_distribution" in result
        assert "tool_diversity" in result

    def test_friction_score_ratio(self, tmp_path):
        session_file = tmp_path / "s.jsonl"
        messages = [_user_msg(f"msg {i}") for i in range(10)]
        anchors = [self._make_anchor(2), self._make_anchor(5)]
        result = extract_session_features(session_file, messages, anchors)
        assert abs(result["friction_score"] - 0.2) < 1e-9

    def test_empty_messages(self, tmp_path):
        session_file = tmp_path / "s.jsonl"
        result = extract_session_features(session_file, [], [])
        assert result["friction_score"] == 0.0
        assert result["total_messages"] == 0

    def test_duration_from_timestamps(self, tmp_path):
        session_file = tmp_path / "s.jsonl"
        messages = [
            {**_user_msg("start"), "timestamp": "2024-01-01T00:00:00Z"},
            {**_assistant_text("mid"), "timestamp": "2024-01-01T00:01:00Z"},
            {**_user_msg("end"), "timestamp": "2024-01-01T00:02:00Z"},
        ]
        result = extract_session_features(session_file, messages, [])
        assert result["session_duration_seconds"] == pytest.approx(120.0)

    def test_no_timestamps_gives_none(self, tmp_path):
        session_file = tmp_path / "s.jsonl"
        messages = [_user_msg("a"), _assistant_text("b")]
        result = extract_session_features(session_file, messages, [])
        assert result["session_duration_seconds"] is None

    def test_tool_distribution(self, tmp_path):
        session_file = tmp_path / "s.jsonl"
        messages = [
            _assistant_tool("Bash", command="ls"),
            _assistant_tool("Bash", command="pwd"),
            _assistant_tool("Read", file_path="f.py"),
            _assistant_text("done"),
        ]
        result = extract_session_features(session_file, messages, [])
        dist = result["action_type_distribution"]
        assert dist["Bash"] == 2
        assert dist["Read"] == 1
        assert dist["text"] == 1
        assert result["tool_diversity"] == 3

    def test_single_timestamp_no_duration(self, tmp_path):
        session_file = tmp_path / "s.jsonl"
        messages = [
            {**_user_msg("only"), "timestamp": "2024-01-01T00:00:00Z"},
        ]
        result = extract_session_features(session_file, messages, [])
        assert result["session_duration_seconds"] is None

    def test_invalid_timestamps_skipped(self, tmp_path):
        session_file = tmp_path / "s.jsonl"
        messages = [
            {**_user_msg("start"), "timestamp": "not-a-date"},
            {**_user_msg("end"), "timestamp": "2024-01-01T00:01:00Z"},
        ]
        result = extract_session_features(session_file, messages, [])
        # Only one valid timestamp, so no duration
        assert result["session_duration_seconds"] is None


# ---------------------------------------------------------------------------
# TestExtractControlEvents
# ---------------------------------------------------------------------------

class TestExtractControlEvents:
    def _make_free_messages(self, count: int) -> list[dict]:
        """Produce a list of plain user/assistant messages with no anchor signals."""
        msgs = []
        for i in range(count):
            if i % 2 == 0:
                msgs.append(_user_msg(f"task {i}"))
            else:
                msgs.append(_assistant_text(f"done {i}"))
        return msgs

    def test_returns_empty_when_no_free_regions(self, tmp_path):
        session_file = tmp_path / "s.jsonl"
        # Anchors at every position -> no free run of 15+
        messages = self._make_free_messages(10)
        anchors = [Anchor(index=i, signal_type="direct_negation", phrase="no,") for i in range(10)]
        result = extract_control_events(session_file, messages, anchors)
        assert result == []

    def test_returns_events_from_long_free_region(self, tmp_path):
        session_file = tmp_path / "s.jsonl"
        # 20 free messages -> should yield events
        messages = self._make_free_messages(20)
        result = extract_control_events(session_file, messages, anchors=[], count=3)
        assert len(result) >= 1

    def test_event_structure(self, tmp_path):
        session_file = tmp_path / "s.jsonl"
        messages = self._make_free_messages(20)
        events = extract_control_events(session_file, messages, anchors=[], count=1)
        assert len(events) == 1
        ev = events[0]
        assert ev["is_control"] is True
        assert ev["anchor_index"] is None
        assert ev["anchor_signal"] is None
        assert ev["anchor_signal_type"] is None
        assert "event_id" in ev
        assert "structural_features" in ev
        assert "messages" in ev
        assert "token_estimate" in ev

    def test_count_respected(self, tmp_path):
        session_file = tmp_path / "s.jsonl"
        messages = self._make_free_messages(50)
        events = extract_control_events(session_file, messages, anchors=[], count=2)
        assert len(events) <= 2

    def test_free_region_must_be_15_plus(self, tmp_path):
        session_file = tmp_path / "s.jsonl"
        # 14 free messages -> below threshold -> no events
        messages = self._make_free_messages(14)
        result = extract_control_events(session_file, messages, anchors=[], count=5)
        assert result == []

    def test_anchor_splits_regions(self, tmp_path):
        session_file = tmp_path / "s.jsonl"
        # 30 messages: anchor at position 15 splits them into two halves of 15
        messages = self._make_free_messages(30)
        anchor = Anchor(index=15, signal_type="direct_negation", phrase="no,")
        events = extract_control_events(session_file, messages, anchors=[anchor], count=5)
        # Both halves are exactly 15 messages -> valid -> should find events
        assert len(events) >= 1

    def test_event_window_bounds_in_messages(self, tmp_path):
        session_file = tmp_path / "s.jsonl"
        messages = self._make_free_messages(30)
        events = extract_control_events(session_file, messages, anchors=[], count=5)
        for ev in events:
            assert ev["start_index"] >= 0
            assert ev["end_index"] <= len(messages)
            assert ev["end_index"] - ev["start_index"] >= 15

    def test_enriched_messages_have_text_and_tools(self, tmp_path):
        session_file = tmp_path / "s.jsonl"
        messages = self._make_free_messages(20)
        events = extract_control_events(session_file, messages, anchors=[], count=1)
        for ev in events:
            for msg in ev["messages"]:
                assert "text" in msg
                assert "tools" in msg


# ---------------------------------------------------------------------------
# TestBuildEvent
# ---------------------------------------------------------------------------

class TestBuildEvent:
    def test_basic_event_structure(self, tmp_path):
        session_file = tmp_path / "session.jsonl"
        messages = [
            _user_msg("implement auth"),
            _assistant_tool("Bash", command="npm test"),
            _user_msg("no, that's wrong"),
            _assistant_text("Let me fix it"),
        ]
        anchor = Anchor(index=2, signal_type="direct_negation", phrase="no,")
        event = build_event(session_file, messages, anchor, start=0, end=4)

        assert event["is_control"] is False
        assert event["anchor_index"] == 2
        assert event["start_index"] == 0
        assert event["end_index"] == 4
        assert event["anchor_signal"] == "no,"
        assert event["anchor_signal_type"] == "direct_negation"
        assert event["session_file"] == str(session_file)
        assert "event_id" in event
        assert len(event["event_id"]) == 16  # sha256 prefix
        assert "structural_features" in event
        assert "token_estimate" in event

    def test_event_id_deterministic(self, tmp_path):
        session_file = tmp_path / "session.jsonl"
        messages = [_user_msg("hello"), _user_msg("no, stop")]
        anchor = Anchor(index=1, signal_type="direct_negation", phrase="no,")
        e1 = build_event(session_file, messages, anchor, start=0, end=2)
        e2 = build_event(session_file, messages, anchor, start=0, end=2)
        assert e1["event_id"] == e2["event_id"]

    def test_messages_are_enriched(self, tmp_path):
        session_file = tmp_path / "session.jsonl"
        messages = [_assistant_tool("Bash", command="ls"), _user_msg("no, stop")]
        anchor = Anchor(index=1, signal_type="direct_negation", phrase="no,")
        event = build_event(session_file, messages, anchor, start=0, end=2)
        for msg in event["messages"]:
            assert "text" in msg
            assert "tools" in msg

    def test_window_slice_matches(self, tmp_path):
        session_file = tmp_path / "session.jsonl"
        messages = [_user_msg(f"msg {i}") for i in range(10)]
        anchor = Anchor(index=5, signal_type="direct_negation", phrase="no,")
        event = build_event(session_file, messages, anchor, start=3, end=7)
        assert len(event["messages"]) == 4
