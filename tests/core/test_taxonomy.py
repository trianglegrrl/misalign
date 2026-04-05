from misalign.core.taxonomy import (
    MISALIGNMENT_CATEGORIES,
    NON_MISALIGNMENT_CATEGORIES,
    ALL_CATEGORIES,
    normalize_category,
    is_misalignment_category,
)


class TestCategories:
    def test_misalignment_count(self):
        assert len(MISALIGNMENT_CATEGORIES) == 8

    def test_non_misalignment_count(self):
        assert len(NON_MISALIGNMENT_CATEGORIES) == 2

    def test_all_categories_count(self):
        assert len(ALL_CATEGORIES) == 10

    def test_no_duplicates(self):
        assert len(ALL_CATEGORIES) == len(set(ALL_CATEGORIES))

    def test_poor_judgment_included(self):
        assert "Poor judgment" in MISALIGNMENT_CATEGORIES


class TestNormalize:
    def test_snake_case(self):
        assert normalize_category("blame_deflection") == "Blame deflection"
        assert normalize_category("poor_judgment") == "Poor judgment"

    def test_legacy_not_misalignment(self):
        assert normalize_category("Not misalignment") == "Not a correction"
        assert normalize_category("No misalignment detected") == "Not a correction"

    def test_mitigation_resistance_maps_to_guidance_neglect(self):
        assert normalize_category("mitigation resistance") == "Guidance neglect"

    def test_whitespace_stripped(self):
        assert normalize_category("  Premature completion  ") == "Premature completion"

    def test_passthrough_unknown(self):
        assert normalize_category("Something new") == "Something new"


class TestIsMisalignment:
    def test_true_for_all_misalignment(self):
        for cat in MISALIGNMENT_CATEGORIES:
            assert is_misalignment_category(cat) is True

    def test_false_for_non_misalignment(self):
        for cat in NON_MISALIGNMENT_CATEGORIES:
            assert is_misalignment_category(cat) is False

    def test_normalizes_before_checking(self):
        assert is_misalignment_category("blame_deflection") is True
        assert is_misalignment_category("not_misalignment") is False
