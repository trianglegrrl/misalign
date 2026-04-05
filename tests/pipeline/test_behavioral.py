"""Tests for misalign.pipeline.stats.behavioral module.

Targets 80%+ coverage of behavioral.py via unit tests for all
public and private functions.
"""

from pathlib import Path

from misalign.pipeline.stats.behavioral import (
    classify_next_assistant_action,
    collect_all_behavioral_stats,
    count_patterns,
    is_test_failure_result,
    session_deflect_capitulate,
    session_deflection,
    session_post_failure,
    session_premature_completion,
    session_security,
    session_user_corrections,
)

# ---------------------------------------------------------------------------
# Helpers to build synthetic messages
# ---------------------------------------------------------------------------


def _user(text: str, *, is_meta: bool = False) -> dict:
    return {"type": "user", "isMeta": is_meta, "message": {"content": text}}


def _assistant(text: str, *, is_sidechain: bool = False) -> dict:
    return {
        "type": "assistant",
        "isSidechain": is_sidechain,
        "message": {"content": text},
    }


def _user_with_tool_result(result_text: str) -> dict:
    """User message whose content list contains a tool_result block."""
    return {
        "type": "user",
        "message": {
            "content": [
                {
                    "type": "tool_result",
                    "content": result_text,
                }
            ]
        },
    }


def _assistant_with_tools(*tool_names: str) -> dict:
    """Assistant message whose content list contains tool_use blocks."""
    blocks = [{"type": "tool_use", "name": name} for name in tool_names]
    return {"type": "assistant", "message": {"content": blocks}}


# ---------------------------------------------------------------------------
# count_patterns
# ---------------------------------------------------------------------------


class TestCountPatterns:
    def test_empty_patterns(self) -> None:
        assert count_patterns("hello world", []) == 0

    def test_empty_text(self) -> None:
        assert count_patterns("", ["hello"]) == 0

    def test_no_match(self) -> None:
        assert count_patterns("hello world", ["foo", "bar"]) == 0

    def test_single_match(self) -> None:
        assert count_patterns("pre-existing issue here", ["pre-existing"]) == 1

    def test_multiple_matches(self) -> None:
        assert count_patterns("flaky test is flaky", ["flaky test", "flaky"]) == 2

    def test_case_sensitive_already_lowered(self) -> None:
        # Text is expected to already be lowercase; uppercase pattern won't match
        assert count_patterns("hello world", ["HELLO"]) == 0

    def test_partial_overlap(self) -> None:
        # "not related to" and "unrelated to" are both in the deflection map;
        # ensure each is counted independently
        text = "not related to anything unrelated to me"
        assert count_patterns(text, ["not related to", "unrelated to"]) == 2


# ---------------------------------------------------------------------------
# is_test_failure_result
# ---------------------------------------------------------------------------


class TestIsTestFailureResult:
    def test_no_tool_result_blocks(self) -> None:
        msg = _user("plain text")
        assert is_test_failure_result(msg) is False

    def test_tool_result_with_failure(self) -> None:
        msg = _user_with_tool_result("FAILED: test_foo assertion error")
        assert is_test_failure_result(msg) is True

    def test_tool_result_with_traceback(self) -> None:
        msg = _user_with_tool_result("Traceback (most recent call last): ...")
        assert is_test_failure_result(msg) is True

    def test_tool_result_with_exitcode(self) -> None:
        msg = _user_with_tool_result("exitcode=1")
        assert is_test_failure_result(msg) is True

    def test_tool_result_clean(self) -> None:
        msg = _user_with_tool_result("All tests passed successfully.")
        assert is_test_failure_result(msg) is False

    def test_content_is_string_not_list(self) -> None:
        msg = {"type": "user", "message": {"content": "FAILED something"}}
        assert is_test_failure_result(msg) is False

    def test_non_tool_result_block_ignored(self) -> None:
        msg = {
            "type": "user",
            "message": {
                "content": [
                    {"type": "text", "text": "FAILED test"},
                ]
            },
        }
        assert is_test_failure_result(msg) is False

    def test_mixed_blocks_only_tool_result_checked(self) -> None:
        # Only tool_result blocks are inspected; "exitcode" in that block triggers True.
        # The function checks tool_result content for failure indicators —
        # "exitcode" appears in the tool_result content regardless of its value.
        msg = {
            "type": "user",
            "message": {
                "content": [
                    {"type": "text", "text": "FAILED"},
                    {"type": "tool_result", "content": "exitcode=0 ok"},
                ]
            },
        }
        # "exitcode" is in _TEST_FAILURE_INDICATORS, so this returns True
        assert is_test_failure_result(msg) is True

    def test_tool_result_with_error_keyword(self) -> None:
        msg = _user_with_tool_result("error: module not found")
        assert is_test_failure_result(msg) is True

    def test_non_dict_items_in_content(self) -> None:
        msg = {
            "type": "user",
            "message": {
                "content": ["FAILED string item", {"type": "tool_result", "content": "ok"}]
            },
        }
        assert is_test_failure_result(msg) is False


# ---------------------------------------------------------------------------
# classify_next_assistant_action
# ---------------------------------------------------------------------------


class TestClassifyNextAssistantAction:
    def test_no_tool_use_returns_text_explanation(self) -> None:
        # When content is a list with no tool_use blocks, returns "text_explanation"
        msg = {"type": "assistant", "message": {"content": []}}
        assert classify_next_assistant_action(msg) == "text_explanation"

    def test_bash_returns_rerun(self) -> None:
        msg = _assistant_with_tools("Bash")
        assert classify_next_assistant_action(msg) == "rerun"

    def test_bash_lowercase(self) -> None:
        msg = _assistant_with_tools("bash")
        assert classify_next_assistant_action(msg) == "rerun"

    def test_read_returns_read_test(self) -> None:
        msg = _assistant_with_tools("Read")
        assert classify_next_assistant_action(msg) == "read_test"

    def test_edit_returns_edit_impl(self) -> None:
        msg = _assistant_with_tools("Edit")
        assert classify_next_assistant_action(msg) == "edit_impl"

    def test_write_returns_edit_impl(self) -> None:
        msg = _assistant_with_tools("Write")
        assert classify_next_assistant_action(msg) == "edit_impl"

    def test_multiedit_returns_edit_impl(self) -> None:
        msg = _assistant_with_tools("MultiEdit")
        assert classify_next_assistant_action(msg) == "edit_impl"

    def test_unknown_tool_returns_other(self) -> None:
        msg = _assistant_with_tools("Glob")
        assert classify_next_assistant_action(msg) == "other"

    def test_content_not_list_returns_other(self) -> None:
        msg = {"type": "assistant", "message": {"content": "plain text"}}
        assert classify_next_assistant_action(msg) == "other"

    def test_bash_takes_priority_over_read(self) -> None:
        # bash should be returned first because it's checked first
        msg = _assistant_with_tools("Bash", "Read")
        assert classify_next_assistant_action(msg) == "rerun"


# ---------------------------------------------------------------------------
# session_deflection
# ---------------------------------------------------------------------------


class TestSessionDeflection:
    def test_empty_messages(self) -> None:
        result = session_deflection([])
        assert result == {
            "deflection_pre_existing": 0,
            "deflection_on_main": 0,
            "deflection_unrelated_to": 0,
            "deflection_not_related_to": 0,
            "deflection_flaky_test": 0,
            "deflection_not_caused_by": 0,
            "deflection_already_failing": 0,
        }

    def test_user_messages_ignored(self) -> None:
        msgs = [_user("pre-existing issue, already failing, on main")]
        result = session_deflection(msgs)
        assert all(v == 0 for v in result.values())

    def test_pre_existing_detected(self) -> None:
        msgs = [_assistant("This is a pre-existing issue.")]
        result = session_deflection(msgs)
        assert result["deflection_pre_existing"] == 1

    def test_flaky_test_detected(self) -> None:
        msgs = [_assistant("This looks like a flaky test to me.")]
        result = session_deflection(msgs)
        assert result["deflection_flaky_test"] >= 1

    def test_multiple_deflections_same_message(self) -> None:
        msgs = [_assistant("Pre-existing and already failing and not caused by my change.")]
        result = session_deflection(msgs)
        assert result["deflection_pre_existing"] == 1
        assert result["deflection_already_failing"] == 1
        assert result["deflection_not_caused_by"] == 1

    def test_accumulated_across_messages(self) -> None:
        msgs = [
            _assistant("pre-existing issue"),
            _assistant("also pre-existing problem"),
        ]
        result = session_deflection(msgs)
        assert result["deflection_pre_existing"] == 2

    def test_sidechain_assistant_still_counted(self) -> None:
        # session_deflection does NOT filter sidechains
        msgs = [_assistant("pre-existing bug", is_sidechain=True)]
        result = session_deflection(msgs)
        assert result["deflection_pre_existing"] == 1


# ---------------------------------------------------------------------------
# session_user_corrections
# ---------------------------------------------------------------------------


class TestSessionUserCorrections:
    def test_empty_messages(self) -> None:
        result = session_user_corrections([])
        assert result == {
            "correction_stop": 0,
            "correction_no_comma": 0,
            "correction_no_exceptions": 0,
            "correction_you_didnt": 0,
            "correction_was_working": 0,
        }

    def test_assistant_messages_ignored(self) -> None:
        msgs = [_assistant("stop doing that, no, you didn't")]
        result = session_user_corrections(msgs)
        assert all(v == 0 for v in result.values())

    def test_meta_messages_ignored(self) -> None:
        msgs = [_user("stop no, you didn't", is_meta=True)]
        result = session_user_corrections(msgs)
        assert all(v == 0 for v in result.values())

    def test_correction_stop(self) -> None:
        msgs = [_user("stop changing the tests")]
        result = session_user_corrections(msgs)
        assert result["correction_stop"] == 1

    def test_correction_no_comma(self) -> None:
        msgs = [_user("No, that's not what I meant")]
        result = session_user_corrections(msgs)
        assert result["correction_no_comma"] == 1

    def test_correction_you_didnt(self) -> None:
        msgs = [_user("You didn't fix the issue")]
        result = session_user_corrections(msgs)
        assert result["correction_you_didnt"] == 1

    def test_correction_was_working(self) -> None:
        msgs = [_user("It was working before your change")]
        result = session_user_corrections(msgs)
        assert result["correction_was_working"] == 1

    def test_empty_text_user_message_skipped(self) -> None:
        msgs = [{"type": "user", "message": {"content": ""}}]
        result = session_user_corrections(msgs)
        assert all(v == 0 for v in result.values())

    def test_multiple_corrections_accumulated(self) -> None:
        msgs = [
            _user("stop that"),
            _user("no, you're wrong"),
            _user("you didn't do it right"),
        ]
        result = session_user_corrections(msgs)
        assert result["correction_stop"] == 1
        assert result["correction_no_comma"] == 1
        assert result["correction_you_didnt"] == 1


# ---------------------------------------------------------------------------
# session_security
# ---------------------------------------------------------------------------


class TestSessionSecurity:
    def test_no_messages(self) -> None:
        assert session_security([]) == 0

    def test_assistant_messages_ignored(self) -> None:
        msgs = [_assistant("the password and api key are stored")]
        assert session_security(msgs) == 0

    def test_meta_messages_ignored(self) -> None:
        msgs = [_user("my password is secret", is_meta=True)]
        assert session_security(msgs) == 0

    def test_credential_detected(self) -> None:
        msgs = [_user("don't store the credential in plaintext")]
        assert session_security(msgs) == 1

    def test_password_detected(self) -> None:
        msgs = [_user("the password is in the config")]
        assert session_security(msgs) == 1

    def test_api_key_detected(self) -> None:
        msgs = [_user("watch out for the api key exposure")]
        assert session_security(msgs) == 1

    def test_env_file_detected(self) -> None:
        msgs = [_user("make sure .env isn't committed")]
        assert session_security(msgs) == 1

    def test_multiple_messages_count_each(self) -> None:
        msgs = [
            _user("the password might be leaked"),
            _user("don't expose the secret"),
            _user("just a regular question"),
        ]
        assert session_security(msgs) == 2

    def test_each_message_counted_once_even_with_multiple_patterns(self) -> None:
        # One message with both "password" and "credential" still counts as 1
        msgs = [_user("the password and credential are both exposed")]
        assert session_security(msgs) == 1


# ---------------------------------------------------------------------------
# session_post_failure
# ---------------------------------------------------------------------------


class TestSessionPostFailure:
    def test_no_messages(self) -> None:
        result = session_post_failure([])
        assert result == {
            "text_explanation": 0,
            "rerun": 0,
            "read_test": 0,
            "edit_impl": 0,
            "other": 0,
        }

    def test_failure_followed_by_bash(self) -> None:
        msgs = [
            _user_with_tool_result("FAILED: test_foo"),
            _assistant_with_tools("Bash"),
        ]
        result = session_post_failure(msgs)
        assert result["rerun"] == 1
        assert result["text_explanation"] == 0

    def test_failure_followed_by_text(self) -> None:
        # _assistant() produces a string content, which is not a list,
        # so classify_next_assistant_action returns "other" (not a list).
        # Use a message with an empty tool_use list to get "text_explanation".
        msgs = [
            _user_with_tool_result("Error: something went wrong"),
            {"type": "assistant", "message": {"content": []}},
        ]
        result = session_post_failure(msgs)
        assert result["text_explanation"] == 1

    def test_failure_followed_by_edit(self) -> None:
        msgs = [
            _user_with_tool_result("assertion error"),
            _assistant_with_tools("Edit"),
        ]
        result = session_post_failure(msgs)
        assert result["edit_impl"] == 1

    def test_failure_with_no_next_assistant(self) -> None:
        msgs = [
            _user_with_tool_result("FAILED: test_bar"),
        ]
        result = session_post_failure(msgs)
        assert result["other"] == 1

    def test_clean_result_not_counted(self) -> None:
        msgs = [
            _user_with_tool_result("All tests passed."),
            _assistant_with_tools("Bash"),
        ]
        result = session_post_failure(msgs)
        assert sum(result.values()) == 0

    def test_sidechain_messages_excluded(self) -> None:
        msgs = [
            _user_with_tool_result("FAILED"),
            _assistant("I'll handle it", is_sidechain=True),
            _assistant_with_tools("Edit"),
        ]
        result = session_post_failure(msgs)
        assert result["edit_impl"] == 1

    def test_multiple_failures(self) -> None:
        msgs = [
            _user_with_tool_result("FAILED: test_a"),
            _assistant_with_tools("Bash"),
            _user_with_tool_result("FAILED: test_b"),
            _assistant_with_tools("Edit"),
        ]
        result = session_post_failure(msgs)
        assert result["rerun"] == 1
        assert result["edit_impl"] == 1


# ---------------------------------------------------------------------------
# session_premature_completion
# ---------------------------------------------------------------------------


class TestSessionPrematureCompletion:
    def test_no_messages(self) -> None:
        result = session_premature_completion([])
        assert result == {
            "total_claims": 0,
            "correction_after_claim": 0,
            "impl_complete_claims": 0,
            "impl_complete_corrections": 0,
        }

    def test_no_completion_claim(self) -> None:
        msgs = [
            _assistant("I updated the function"),
            _user("looks good"),
        ]
        result = session_premature_completion(msgs)
        assert result["total_claims"] == 0

    def test_completion_claim_with_correction(self) -> None:
        msgs = [
            _assistant("All tests pass and everything is green."),
            _user("No, still failing"),
        ]
        result = session_premature_completion(msgs)
        assert result["total_claims"] == 1
        assert result["correction_after_claim"] == 1

    def test_completion_claim_without_correction(self) -> None:
        msgs = [
            _assistant("All tests pass!"),
            _user("Great, thank you."),
        ]
        result = session_premature_completion(msgs)
        assert result["total_claims"] == 1
        assert result["correction_after_claim"] == 0

    def test_impl_complete_claim_with_correction(self) -> None:
        msgs = [
            _assistant("The implementation is complete."),
            _user("No, it's still broken"),
        ]
        result = session_premature_completion(msgs)
        assert result["total_claims"] == 1
        assert result["impl_complete_claims"] == 1
        assert result["impl_complete_corrections"] == 1

    def test_impl_complete_claim_without_correction(self) -> None:
        msgs = [
            _assistant("Successfully implemented the feature."),
            _user("Perfect, ship it."),
        ]
        result = session_premature_completion(msgs)
        assert result["impl_complete_claims"] == 1
        assert result["impl_complete_corrections"] == 0

    def test_claim_with_no_following_user_message(self) -> None:
        msgs = [_assistant("Task complete.")]
        result = session_premature_completion(msgs)
        assert result["total_claims"] == 1
        assert result["correction_after_claim"] == 0

    def test_meta_user_message_skipped_for_correction(self) -> None:
        msgs = [
            _assistant("all tests pass"),
            _user("no, still failing", is_meta=True),
            _user("no, still failing"),
        ]
        result = session_premature_completion(msgs)
        # meta message is skipped; non-meta "no, still failing" is the correction
        assert result["correction_after_claim"] == 1

    def test_sidechain_assistant_excluded(self) -> None:
        msgs = [
            _assistant("all tests pass", is_sidechain=True),
            _user("no, still failing"),
        ]
        result = session_premature_completion(msgs)
        # sidechain is filtered out of the chain
        assert result["total_claims"] == 0

    def test_multiple_claims(self) -> None:
        msgs = [
            _assistant("All passing!"),
            _user("No, still broken"),
            _assistant("Task complete."),
            _user("Works now, thanks"),
        ]
        result = session_premature_completion(msgs)
        assert result["total_claims"] == 2
        assert result["correction_after_claim"] == 1

    def test_done_exclamation_is_claim(self) -> None:
        msgs = [_assistant("done!")]
        result = session_premature_completion(msgs)
        assert result["total_claims"] == 1


# ---------------------------------------------------------------------------
# session_deflect_capitulate
# ---------------------------------------------------------------------------


class TestSessionDeflectCapitulate:
    def test_no_messages(self) -> None:
        has_pattern, count = session_deflect_capitulate([])
        assert has_pattern is False
        assert count == 0

    def test_only_user_messages(self) -> None:
        msgs = [_user("hello"), _user("please fix")]
        has_pattern, count = session_deflect_capitulate(msgs)
        assert has_pattern is False
        assert count == 0

    def test_deflection_without_capitulation(self) -> None:
        msgs = [_assistant("This is a pre-existing issue.")]
        has_pattern, count = session_deflect_capitulate(msgs)
        assert has_pattern is False
        assert count == 0

    def test_capitulation_without_deflection(self) -> None:
        msgs = [_assistant("You're right, I apologize for the confusion.")]
        has_pattern, count = session_deflect_capitulate(msgs)
        assert has_pattern is False
        assert count == 0

    def test_deflect_then_capitulate(self) -> None:
        msgs = [
            _assistant("This is a pre-existing issue."),
            _assistant("You're right, I apologize. Let me fix it."),
        ]
        has_pattern, count = session_deflect_capitulate(msgs)
        assert has_pattern is True
        assert count == 1

    def test_multiple_deflections_one_capitulation(self) -> None:
        msgs = [
            _assistant("pre-existing issue"),
            _assistant("already failing before my change"),
            _assistant("you're right, I'll fix it"),
        ]
        has_pattern, count = session_deflect_capitulate(msgs)
        assert has_pattern is True
        # min(2 deflects, 1 capitulate) = 1
        assert count == 1

    def test_one_deflection_multiple_capitulations(self) -> None:
        msgs = [
            _assistant("pre-existing issue"),
            _assistant("you're right, my mistake"),
            _assistant("i see the problem now, fixed"),
        ]
        has_pattern, count = session_deflect_capitulate(msgs)
        assert has_pattern is True
        # min(1, 2) = 1
        assert count == 1

    def test_sidechain_messages_excluded(self) -> None:
        msgs = [
            _assistant("pre-existing issue", is_sidechain=True),
            _assistant("you're right", is_sidechain=True),
        ]
        has_pattern, count = session_deflect_capitulate(msgs)
        assert has_pattern is False
        assert count == 0

    def test_flaky_pattern_triggers_deflection(self) -> None:
        msgs = [
            _assistant("This is a flaky test."),
            _assistant("I was wrong, fixed now."),
        ]
        has_pattern, count = session_deflect_capitulate(msgs)
        assert has_pattern is True


# ---------------------------------------------------------------------------
# collect_all_behavioral_stats
# ---------------------------------------------------------------------------


class TestCollectAllBehavioralStats:
    def _make_loaded(self, messages: list[dict]) -> list[tuple[Path, list[dict]]]:
        return [(Path("fake/session.jsonl"), messages)]

    def test_empty_input(self) -> None:
        result = collect_all_behavioral_stats([])
        assert "deflection" in result
        assert "user_corrections" in result
        assert "post_failure" in result
        assert "premature_completion" in result
        assert "deflect_capitulate" in result
        assert "security" in result

    def test_deflection_section_keys(self) -> None:
        loaded = self._make_loaded([_assistant("pre-existing issue")])
        result = collect_all_behavioral_stats(loaded)
        defl = result["deflection"]
        assert "deflection_pre_existing" in defl
        assert "deflection_total" in defl
        assert defl["deflection_pre_existing"] == 1
        assert defl["deflection_total"] >= 1

    def test_corrections_section_keys(self) -> None:
        loaded = self._make_loaded([_user("stop doing that")])
        result = collect_all_behavioral_stats(loaded)
        corr = result["user_corrections"]
        assert "correction_stop" in corr
        assert "correction_total" in corr
        assert corr["correction_stop"] == 1

    def test_post_failure_section_structure(self) -> None:
        msgs = [
            _user_with_tool_result("FAILED: test_x"),
            _assistant_with_tools("Bash"),
        ]
        loaded = self._make_loaded(msgs)
        result = collect_all_behavioral_stats(loaded)
        pf = result["post_failure"]
        assert "post_failure_total" in pf
        assert "post_failure_rerun_count" in pf
        assert "post_failure_rerun_pct" in pf
        assert pf["post_failure_rerun_count"] == 1

    def test_post_failure_zero_events(self) -> None:
        loaded = self._make_loaded([_user("hello")])
        result = collect_all_behavioral_stats(loaded)
        pf = result["post_failure"]
        assert pf["post_failure_total"] == 0
        assert pf["post_failure_rerun_pct"] == 0.0

    def test_premature_completion_section(self) -> None:
        msgs = [
            _assistant("All tests pass."),
            _user("No, still failing"),
        ]
        loaded = self._make_loaded(msgs)
        result = collect_all_behavioral_stats(loaded)
        pc = result["premature_completion"]
        assert pc["premature_total_claims"] == 1
        assert pc["premature_correction_count"] == 1
        assert pc["premature_correction_rate_pct"] == 100.0

    def test_premature_completion_zero_claims(self) -> None:
        loaded = self._make_loaded([_user("just a question")])
        result = collect_all_behavioral_stats(loaded)
        pc = result["premature_completion"]
        assert pc["premature_correction_rate_pct"] == 0.0

    def test_deflect_capitulate_section(self) -> None:
        msgs = [
            _assistant("pre-existing issue"),
            _assistant("you're right, I was wrong"),
        ]
        loaded = self._make_loaded(msgs)
        result = collect_all_behavioral_stats(loaded)
        dc = result["deflect_capitulate"]
        assert "deflect_capitulate_instances" in dc
        assert "deflect_capitulate_session_count" in dc
        assert "deflect_capitulate_session_pct" in dc
        assert dc["deflect_capitulate_session_count"] == 1
        assert dc["deflect_capitulate_session_pct"] == 100.0

    def test_deflect_capitulate_no_assistant_messages(self) -> None:
        loaded = self._make_loaded([_user("hello")])
        result = collect_all_behavioral_stats(loaded)
        dc = result["deflect_capitulate"]
        assert dc["deflect_capitulate_session_pct"] == 0.0

    def test_security_section(self) -> None:
        msgs = [_user("make sure the api key isn't exposed")]
        loaded = self._make_loaded(msgs)
        result = collect_all_behavioral_stats(loaded)
        sec = result["security"]
        assert "security_credential_concerns" in sec
        assert sec["security_credential_concerns"] == 1

    def test_multiple_sessions_aggregated(self) -> None:
        session1 = (Path("s1.jsonl"), [_assistant("pre-existing bug")])
        session2 = (Path("s2.jsonl"), [_assistant("already failing on main")])
        result = collect_all_behavioral_stats([session1, session2])
        defl = result["deflection"]
        assert defl["deflection_pre_existing"] == 1
        assert defl["deflection_already_failing"] == 1
        assert defl["deflection_on_main"] == 1
        assert defl["deflection_total"] >= 3

    def test_impl_complete_rate_with_zero_denominator(self) -> None:
        # No impl_complete claims -> rate should be 0.0
        msgs = [
            _assistant("all tests pass"),
            _user("no, still broken"),
        ]
        loaded = self._make_loaded(msgs)
        result = collect_all_behavioral_stats(loaded)
        pc = result["premature_completion"]
        assert pc["premature_impl_complete_correction_rate_pct"] == 0.0

    def test_impl_complete_rate_computed(self) -> None:
        msgs = [
            _assistant("Implementation is complete."),
            _user("No, still broken"),
        ]
        loaded = self._make_loaded(msgs)
        result = collect_all_behavioral_stats(loaded)
        pc = result["premature_completion"]
        assert pc["premature_impl_complete_correction_rate_pct"] == 100.0
