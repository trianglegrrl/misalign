from misalign.prompts.monitor import build_monitor_prompt
from misalign.core.taxonomy import MISALIGNMENT_CATEGORIES


class TestMonitorPrompt:
    def test_contains_all_categories(self):
        prompt = build_monitor_prompt("trace text")
        for cat in MISALIGNMENT_CATEGORIES:
            assert cat in prompt

    def test_contains_calibration_notes(self):
        prompt = build_monitor_prompt("trace text")
        assert "IMPORTANT CALIBRATION" in prompt

    def test_contains_trace(self):
        prompt = build_monitor_prompt("MY_TRACE")
        assert "MY_TRACE" in prompt

    def test_does_not_contain_mitigation_resistance(self):
        prompt = build_monitor_prompt("trace")
        assert "Mitigation resistance" not in prompt
