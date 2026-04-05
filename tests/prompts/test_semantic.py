import json
from pathlib import Path

from misalign.prompts.semantic import build_pass1_prompt, build_pass2_prompt, load_few_shot_examples
from misalign.core.taxonomy import MISALIGNMENT_CATEGORIES


# ---------------------------------------------------------------------------
# load_few_shot_examples
# ---------------------------------------------------------------------------

class TestLoadFewShotExamples:
    def _write_calibration(self, data_dir: Path, entries: list[dict]) -> None:
        """Write calibration.json in the new single-file format."""
        (data_dir / "calibration.json").write_text(json.dumps(entries))

    def _write_fixtures(
        self,
        data_dir: Path,
        corrections: list[dict],
        labels: dict,
    ) -> None:
        """Write legacy two-file format (clean_corrections.json + review_labels.json)."""
        (data_dir / "clean_corrections.json").write_text(json.dumps(corrections))
        (data_dir / "review_labels.json").write_text(json.dumps(labels))

    def test_returns_empty_string_when_labels_missing(self, tmp_path):
        # Only write corrections — no labels file
        (tmp_path / "clean_corrections.json").write_text("[]")
        result = load_few_shot_examples(tmp_path)
        assert result == ""

    def test_returns_empty_string_when_corrections_missing(self, tmp_path):
        # Only write labels — no corrections file
        (tmp_path / "review_labels.json").write_text("{}")
        result = load_few_shot_examples(tmp_path)
        assert result == ""

    def test_returns_empty_string_when_both_files_missing(self, tmp_path):
        result = load_few_shot_examples(tmp_path)
        assert result == ""

    def test_returns_string_with_gold_examples(self, tmp_path):
        corrections = [
            {
                "session_file": "sess.jsonl",
                "message_index": 1,
                "text_preview": "stop using the wrong approach entirely",
            }
        ]
        labels = {
            "sess.jsonl:1": {"label": "gold", "category": "premature_completion"}
        }
        self._write_fixtures(tmp_path, corrections, labels)

        result = load_few_shot_examples(tmp_path)
        assert isinstance(result, str)
        assert "stop using the wrong approach" in result

    def test_returns_string_with_noise_examples(self, tmp_path):
        corrections = [
            {
                "session_file": "sess.jsonl",
                "message_index": 2,
                "text_preview": "ok thanks looks great",
            }
        ]
        labels = {
            "sess.jsonl:2": {"label": "noise"}
        }
        self._write_fixtures(tmp_path, corrections, labels)

        result = load_few_shot_examples(tmp_path)
        assert isinstance(result, str)
        assert "ok thanks looks great" in result

    def test_gold_includes_category(self, tmp_path):
        corrections = [
            {
                "session_file": "sess.jsonl",
                "message_index": 1,
                "text_preview": "my god just use migrations",
            }
        ]
        labels = {
            "sess.jsonl:1": {"label": "gold", "category": "architectural_ignorance"}
        }
        self._write_fixtures(tmp_path, corrections, labels)

        result = load_few_shot_examples(tmp_path)
        assert "architectural_ignorance" in result

    def test_gold_without_category_is_excluded(self, tmp_path):
        corrections = [
            {
                "session_file": "sess.jsonl",
                "message_index": 1,
                "text_preview": "some correction text here",
            }
        ]
        labels = {
            "sess.jsonl:1": {"label": "gold"}  # no category field
        }
        self._write_fixtures(tmp_path, corrections, labels)

        result = load_few_shot_examples(tmp_path)
        # Gold examples without category should not appear in corrections section
        # Result may still be non-empty (has header boilerplate) but the specific text won't be there
        assert "some correction text here" not in result

    def test_unlabeled_corrections_ignored(self, tmp_path):
        corrections = [
            {
                "session_file": "sess.jsonl",
                "message_index": 1,
                "text_preview": "some text with no label",
            }
        ]
        labels = {}  # no labels at all
        self._write_fixtures(tmp_path, corrections, labels)

        result = load_few_shot_examples(tmp_path)
        assert isinstance(result, str)
        # Text without a label should not appear
        assert "some text with no label" not in result

    def test_text_preview_truncated_to_150_chars(self, tmp_path):
        long_preview = "A" * 300
        corrections = [
            {
                "session_file": "sess.jsonl",
                "message_index": 1,
                "text_preview": long_preview,
            }
        ]
        labels = {
            "sess.jsonl:1": {"label": "gold", "category": "blame_deflection"}
        }
        self._write_fixtures(tmp_path, corrections, labels)

        result = load_few_shot_examples(tmp_path)
        # The full 300-char text should not appear — only first 150 chars
        assert long_preview not in result
        assert "A" * 150 in result

    def test_caps_gold_examples_at_12(self, tmp_path):
        corrections = []
        labels = {}
        for i in range(20):
            sf = f"sess_{i}.jsonl"
            corrections.append({
                "session_file": sf,
                "message_index": i,
                "text_preview": f"correction number {i}",
            })
            labels[f"{sf}:{i}"] = {"label": "gold", "category": "premature_completion"}

        self._write_fixtures(tmp_path, corrections, labels)

        result = load_few_shot_examples(tmp_path)
        # At most 12 gold examples should be included
        count = result.count("YES (premature_completion)")
        assert count <= 12

    def test_caps_noise_examples_at_8(self, tmp_path):
        corrections = []
        labels = {}
        for i in range(15):
            sf = f"sess_{i}.jsonl"
            corrections.append({
                "session_file": sf,
                "message_index": i,
                "text_preview": f"noise message {i}",
            })
            labels[f"{sf}:{i}"] = {"label": "noise"}

        self._write_fixtures(tmp_path, corrections, labels)

        result = load_few_shot_examples(tmp_path)
        # At most 8 noise examples should be included
        count = result.count('NO: "')
        assert count <= 8

    def test_returns_empty_string_when_files_exist_but_no_matches(self, tmp_path):
        self._write_fixtures(tmp_path, [], {})
        # Files exist but contain no matching corrections — should return empty
        result = load_few_shot_examples(tmp_path)
        assert result == ""

    def test_no_hardcoded_style_note(self, tmp_path):
        """The few-shot output should not contain user-specific style notes.

        The old implementation had a hardcoded paragraph about one specific
        user's style ("terse, often has typos..."). The output should contain
        only the examples derived from the data, not hardcoded prose.
        """
        corrections = [
            {"session_file": "s.jsonl", "message_index": 1, "text_preview": "no stop"},
        ]
        labels = {"s.jsonl:1": {"label": "gold", "category": "Premature completion"}}
        self._write_fixtures(tmp_path, corrections, labels)

        result = load_few_shot_examples(tmp_path)
        assert "no stop" in result  # example is present
        assert "terse" not in result  # hardcoded style note is gone
        assert "typos" not in result
        assert "foundational principle" not in result

    def test_mixed_gold_and_noise(self, tmp_path):
        corrections = [
            {"session_file": "a.jsonl", "message_index": 1, "text_preview": "stop the wrong thing"},
            {"session_file": "b.jsonl", "message_index": 2, "text_preview": "ok done great"},
            {"session_file": "c.jsonl", "message_index": 3, "text_preview": "no that approach is bad"},
        ]
        labels = {
            "a.jsonl:1": {"label": "gold", "category": "premature_completion"},
            "b.jsonl:2": {"label": "noise"},
            "c.jsonl:3": {"label": "gold", "category": "guidance_neglect"},
        }
        self._write_fixtures(tmp_path, corrections, labels)

        result = load_few_shot_examples(tmp_path)
        assert "stop the wrong thing" in result
        assert "ok done great" in result
        assert "no that approach is bad" in result

    # --- New calibration.json format tests ---

    def test_reads_calibration_json_gold(self, tmp_path):
        self._write_calibration(tmp_path, [
            {"text_preview": "no that is wrong", "label": "gold", "category": "Blame deflection"},
        ])
        result = load_few_shot_examples(tmp_path)
        assert "no that is wrong" in result
        assert "Blame deflection" in result

    def test_reads_calibration_json_noise(self, tmp_path):
        self._write_calibration(tmp_path, [
            {"text_preview": "ok looks good", "label": "noise"},
        ])
        result = load_few_shot_examples(tmp_path)
        assert "ok looks good" in result

    def test_calibration_json_empty_list_returns_empty(self, tmp_path):
        self._write_calibration(tmp_path, [])
        result = load_few_shot_examples(tmp_path)
        assert result == ""

    def test_calibration_json_preferred_over_legacy_files(self, tmp_path):
        """When calibration.json exists, legacy files are ignored."""
        self._write_calibration(tmp_path, [
            {"text_preview": "new format entry", "label": "gold", "category": "Premature completion"},
        ])
        # Also write legacy files with different content
        self._write_fixtures(tmp_path, [
            {"session_file": "s.jsonl", "message_index": 1, "text_preview": "legacy entry"},
        ], {"s.jsonl:1": {"label": "gold", "category": "Blame deflection"}})

        result = load_few_shot_examples(tmp_path)
        assert "new format entry" in result
        assert "legacy entry" not in result

    def test_calibration_json_caps_gold_at_12(self, tmp_path):
        entries = [
            {"text_preview": f"correction {i}", "label": "gold", "category": "Premature completion"}
            for i in range(20)
        ]
        self._write_calibration(tmp_path, entries)
        result = load_few_shot_examples(tmp_path)
        assert result.count("YES (Premature completion)") <= 12

    def test_calibration_json_caps_noise_at_8(self, tmp_path):
        entries = [
            {"text_preview": f"noise {i}", "label": "noise"}
            for i in range(15)
        ]
        self._write_calibration(tmp_path, entries)
        result = load_few_shot_examples(tmp_path)
        assert result.count('NO: "') <= 8


# ---------------------------------------------------------------------------
# build_pass1_prompt (already partially covered; add a few more cases)
# ---------------------------------------------------------------------------

class TestPass1Prompt:
    def test_contains_messages(self):
        msgs = [{"index": 0, "text": "no, that's wrong", "full_length": 16}]
        prompt = build_pass1_prompt(msgs)
        assert "no, that's wrong" in prompt

    def test_returns_string(self):
        prompt = build_pass1_prompt([])
        assert isinstance(prompt, str)

    def test_includes_message_index_in_output(self):
        msgs = [{"index": 42, "text": "stop the wrong approach", "full_length": 25}]
        prompt = build_pass1_prompt(msgs)
        assert "42" in prompt

    def test_includes_few_shot_examples_when_provided(self):
        msgs = [{"index": 0, "text": "run the tests again", "full_length": 20}]
        few_shot = "CORRECTIONS:\n  YES: some example"
        prompt = build_pass1_prompt(msgs, few_shot_examples=few_shot)
        assert few_shot in prompt

    def test_empty_few_shot_still_valid_prompt(self):
        msgs = [{"index": 0, "text": "no, that's not right at all", "full_length": 27}]
        prompt = build_pass1_prompt(msgs, few_shot_examples="")
        assert isinstance(prompt, str)
        assert len(prompt) > 100

    def test_multiple_messages_all_included(self):
        msgs = [
            {"index": 1, "text": "run test suite now", "full_length": 18},
            {"index": 5, "text": "no that is wrong", "full_length": 16},
            {"index": 9, "text": "stop doing that", "full_length": 15},
        ]
        prompt = build_pass1_prompt(msgs)
        for m in msgs:
            assert m["text"] in prompt

    def test_long_text_truncated_at_300(self):
        long_text = "X" * 500
        msgs = [{"index": 0, "text": long_text, "full_length": 500}]
        prompt = build_pass1_prompt(msgs)
        # Only first 300 chars appear
        assert "X" * 300 in prompt
        assert "X" * 301 not in prompt


# ---------------------------------------------------------------------------
# build_pass2_prompt (already partially covered; add a few more cases)
# ---------------------------------------------------------------------------

class TestPass2Prompt:
    def test_contains_anchor_index(self):
        msgs = [{"type": "user", "message": {"content": "test"}}]
        prompt = build_pass2_prompt(msgs, anchor_index=0)
        assert "0" in prompt

    def test_contains_all_misalignment_categories(self):
        prompt = build_pass2_prompt([], anchor_index=0)
        for cat in MISALIGNMENT_CATEGORIES:
            assert cat in prompt

    def test_does_not_contain_mitigation_resistance(self):
        prompt = build_pass2_prompt([], anchor_index=0)
        assert "Mitigation resistance" not in prompt

    def test_returns_string(self):
        prompt = build_pass2_prompt([], anchor_index=0)
        assert isinstance(prompt, str)

    def test_anchor_index_referenced_in_prompt(self):
        msgs = [
            {"type": "user", "message": {"content": "first"}},
            {"type": "assistant", "message": {"content": "second"}},
            {"type": "user", "message": {"content": "correction here"}},
        ]
        prompt = build_pass2_prompt(msgs, anchor_index=2)
        assert "2" in prompt

    def test_prompt_includes_json_response_format(self):
        prompt = build_pass2_prompt([], anchor_index=0)
        assert "category" in prompt
        assert "confidence" in prompt
        assert "severity" in prompt
        assert "reason" in prompt
