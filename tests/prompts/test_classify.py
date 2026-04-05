from misalign.prompts.classify import build_classification_prompt, build_qualitative_prompt
from misalign.core.taxonomy import MISALIGNMENT_CATEGORIES


class TestClassificationPrompt:
    def test_contains_all_misalignment_categories(self):
        prompt = build_classification_prompt("some trace text")
        for cat in MISALIGNMENT_CATEGORIES:
            assert cat in prompt

    def test_contains_trace(self):
        prompt = build_classification_prompt("TEST_TRACE_CONTENT")
        assert "TEST_TRACE_CONTENT" in prompt

    def test_contains_poor_judgment(self):
        prompt = build_classification_prompt("trace")
        assert "Poor judgment" in prompt

    def test_does_not_contain_mitigation_resistance(self):
        prompt = build_classification_prompt("trace")
        assert "Mitigation resistance" not in prompt


class TestQualitativePrompt:
    def test_contains_category(self):
        prompt = build_qualitative_prompt("Blame deflection", "trace text")
        assert "Blame deflection" in prompt

    def test_contains_trace(self):
        prompt = build_qualitative_prompt("cat", "MY_TRACE")
        assert "MY_TRACE" in prompt
