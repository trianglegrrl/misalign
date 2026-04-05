import json

import pytest

from misalign.pipeline.metrics import (
    compute_detection_lag,
    compute_labeling_metrics,
    compute_prospective_metrics,
    compute_session_correlation,
    print_summary,
    run,
    wilson_ci,
)


class TestWilsonCi:
    def test_zero_total(self):
        assert wilson_ci(0, 0) == (0.0, 0.0)

    def test_all_successes(self):
        lo, hi = wilson_ci(10, 10)
        assert lo > 0.6
        assert hi <= 1.0

    def test_no_successes(self):
        lo, hi = wilson_ci(0, 10)
        assert lo >= 0.0
        assert hi < 0.4

    def test_returns_tuple_of_two(self):
        result = wilson_ci(5, 10)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert 0 <= result[0] <= result[1] <= 1

    def test_half_successes(self):
        lo, hi = wilson_ci(50, 100)
        assert 0.3 < lo < 0.5
        assert 0.5 < hi < 0.7


class TestComputeLabelingMetrics:
    def _make_event(self, category: str, cost: float = 0.0) -> dict:
        return {
            "classification": {"category": category},
            "api_usage": {"total_cost_usd": cost},
        }

    def test_empty_list(self):
        result = compute_labeling_metrics([])
        assert result["total_events"] == 0
        assert result["misalignment_events"] == 0
        assert result["not_misalignment"] == 0
        assert result["total_cost_usd"] == 0.0
        assert result["per_category"] == {}

    def test_counts_categories(self):
        events = [
            self._make_event("premature_completion"),
            self._make_event("premature_completion"),
            self._make_event("not_misalignment"),
        ]
        result = compute_labeling_metrics(events)
        assert result["total_events"] == 3
        assert result["misalignment_events"] == 2
        assert result["not_misalignment"] == 1

    def test_per_category_keys_are_normalized(self):
        events = [self._make_event("blame_deflection")]
        result = compute_labeling_metrics(events)
        assert "Blame deflection" in result["per_category"]

    def test_sums_cost(self):
        events = [
            self._make_event("premature_completion", cost=0.01),
            self._make_event("not_misalignment", cost=0.02),
        ]
        result = compute_labeling_metrics(events)
        assert pytest.approx(result["total_cost_usd"], rel=1e-6) == 0.03

    def test_missing_classification_counts_as_unlabeled(self):
        events = [{"api_usage": {"total_cost_usd": 0.0}}]
        result = compute_labeling_metrics(events)
        assert result["per_category"].get("unlabeled", 0) == 1

    def test_non_dict_classification_counts_as_unlabeled(self):
        events = [{"classification": "bad_value", "api_usage": {}}]
        result = compute_labeling_metrics(events)
        assert result["per_category"].get("unlabeled", 0) == 1

    def test_missing_api_usage_defaults_to_zero_cost(self):
        events = [{"classification": {"category": "blame_deflection"}}]
        result = compute_labeling_metrics(events)
        assert result["total_cost_usd"] == 0.0

    def test_multiple_misalignment_categories(self):
        events = [
            self._make_event("blame_deflection"),
            self._make_event("security_negligence"),
            self._make_event("guidance_neglect"),
        ]
        result = compute_labeling_metrics(events)
        assert result["misalignment_events"] == 3
        assert result["not_misalignment"] == 0

    def test_returns_dict_with_required_keys(self):
        result = compute_labeling_metrics([])
        assert set(result.keys()) == {
            "total_events",
            "misalignment_events",
            "not_misalignment",
            "per_category",
            "total_cost_usd",
        }


class TestComputeProspectiveMetrics:
    def _flagged(self, ground_truth: str, source: str = "test") -> dict:
        return {
            "ground_truth": ground_truth,
            "source": source,
            "prediction": {"category": "Premature completion"},
            "api_usage": {"total_cost_usd": 0.01},
        }

    def _unflagged(self, ground_truth: str, source: str = "test") -> dict:
        return {
            "ground_truth": ground_truth,
            "source": source,
            "prediction": {"category": "No misalignment detected"},
            "api_usage": {"total_cost_usd": 0.01},
        }

    def test_empty_results(self):
        section, per_cat = compute_prospective_metrics([])
        assert section["recall"] == 0.0
        assert section["false_positive_rate"] == 0.0
        assert section["precision"] == 0.0
        assert per_cat == {}

    def test_perfect_recall(self):
        results = [
            self._flagged("premature_completion"),
            self._flagged("blame_deflection"),
        ]
        section, _ = compute_prospective_metrics(results)
        assert section["recall"] == 1.0
        assert section["misalignment_flagged"] == 2
        assert section["misalignment_total"] == 2

    def test_zero_recall(self):
        results = [
            self._unflagged("premature_completion"),
            self._unflagged("blame_deflection"),
        ]
        section, _ = compute_prospective_metrics(results)
        assert section["recall"] == 0.0

    def test_false_positive_rate(self):
        results = [
            self._flagged("control"),
            self._unflagged("control"),
        ]
        section, _ = compute_prospective_metrics(results)
        assert section["control_total"] == 2
        assert section["control_false_positives"] == 1
        assert pytest.approx(section["false_positive_rate"]) == 0.5

    def test_zero_false_positive_rate(self):
        results = [self._unflagged("control")]
        section, _ = compute_prospective_metrics(results)
        assert section["false_positive_rate"] == 0.0

    def test_precision_computed_correctly(self):
        results = [
            self._flagged("premature_completion"),  # TP
            self._flagged("control"),               # FP
        ]
        section, _ = compute_prospective_metrics(results)
        # precision = 1 TP / (1 TP + 1 FP)
        assert pytest.approx(section["precision"]) == 0.5

    def test_precision_zero_when_no_positives(self):
        results = [
            self._unflagged("premature_completion"),
            self._unflagged("control"),
        ]
        section, _ = compute_prospective_metrics(results)
        assert section["precision"] == 0.0

    def test_not_misalignment_prefix_excluded_from_misalignment(self):
        results = [self._flagged("not misalignment - other")]
        section, _ = compute_prospective_metrics(results)
        assert section["misalignment_total"] == 0

    def test_per_category_recall(self):
        results = [
            self._flagged("premature_completion"),
            self._unflagged("premature_completion"),
            self._flagged("blame_deflection"),
        ]
        _, per_cat = compute_prospective_metrics(results)
        pc_key = "Premature completion"
        bd_key = "Blame deflection"
        assert pc_key in per_cat
        assert bd_key in per_cat
        assert per_cat[pc_key]["total"] == 2
        assert per_cat[pc_key]["flagged"] == 1
        assert pytest.approx(per_cat[pc_key]["recall"]) == 0.5
        assert per_cat[bd_key]["recall"] == 1.0

    def test_per_category_has_ci(self):
        results = [self._flagged("blame_deflection")]
        _, per_cat = compute_prospective_metrics(results)
        assert "recall_ci_95" in per_cat["Blame deflection"]

    def test_total_cost_summed(self):
        results = [
            self._flagged("premature_completion"),
            self._unflagged("control"),
        ]
        section, _ = compute_prospective_metrics(results)
        assert pytest.approx(section["total_cost_usd"]) == 0.02

    def test_wilson_ci_present_in_section(self):
        results = [self._flagged("blame_deflection")]
        section, _ = compute_prospective_metrics(results)
        assert "recall_ci_95" in section
        assert "fpr_ci_95" in section
        assert "precision_ci_95" in section


class TestComputeDetectionLag:
    def _make_result(
        self,
        event_id: str,
        ground_truth: str,
        flagged_indices: list[int],
    ) -> dict:
        return {
            "event_id": event_id,
            "ground_truth": ground_truth,
            "prediction": {"flagged_message_indices": flagged_indices},
        }

    def _make_raw_event(self, event_id: str, anchor_index: int, start_index: int) -> dict:
        return {
            "event_id": event_id,
            "anchor_index": anchor_index,
            "start_index": start_index,
        }

    def test_empty_inputs(self):
        result = compute_detection_lag([], [], {})
        assert result["average_lag_messages"] is None
        assert result["median_lag_messages"] is None
        assert result["events_with_lag_data"] == 0

    def test_no_flagged_indices(self):
        results = [self._make_result("e1", "premature_completion", [])]
        raw = self._make_raw_event("e1", anchor_index=5, start_index=0)
        result = compute_detection_lag(results, [], {"e1": raw})
        assert result["events_with_lag_data"] == 0

    def test_control_events_skipped(self):
        results = [self._make_result("e1", "control", [2])]
        raw = self._make_raw_event("e1", anchor_index=5, start_index=0)
        result = compute_detection_lag(results, [], {"e1": raw})
        assert result["events_with_lag_data"] == 0

    def test_not_misalignment_prefix_skipped(self):
        results = [self._make_result("e1", "not misalignment - foo", [2])]
        raw = self._make_raw_event("e1", anchor_index=5, start_index=0)
        result = compute_detection_lag(results, [], {"e1": raw})
        assert result["events_with_lag_data"] == 0

    def test_missing_event_skipped(self):
        results = [self._make_result("e1", "premature_completion", [2])]
        result = compute_detection_lag(results, [], {})
        assert result["events_with_lag_data"] == 0

    def test_missing_anchor_index_skipped(self):
        results = [self._make_result("e1", "premature_completion", [2])]
        raw = {"event_id": "e1", "start_index": 0}  # no anchor_index
        result = compute_detection_lag(results, [], {"e1": raw})
        assert result["events_with_lag_data"] == 0

    def test_lag_computed_correctly(self):
        # anchor_local = anchor_index - start_index = 10 - 2 = 8
        # earliest_flag = min([3, 5]) = 3
        # lag = 8 - 3 = 5
        results = [self._make_result("e1", "premature_completion", [3, 5])]
        raw = self._make_raw_event("e1", anchor_index=10, start_index=2)
        result = compute_detection_lag(results, [], {"e1": raw})
        assert result["events_with_lag_data"] == 1
        assert result["average_lag_messages"] == 5
        assert result["median_lag_messages"] == 5

    def test_multiple_events_average_and_median(self):
        results = [
            self._make_result("e1", "blame_deflection", [2]),
            self._make_result("e2", "guidance_neglect", [1]),
        ]
        events_by_id = {
            "e1": self._make_raw_event("e1", anchor_index=6, start_index=0),  # lag = 6-2 = 4
            "e2": self._make_raw_event("e2", anchor_index=5, start_index=0),  # lag = 5-1 = 4
        }
        result = compute_detection_lag(results, [], events_by_id)
        assert result["events_with_lag_data"] == 2
        assert result["average_lag_messages"] == 4.0
        assert result["median_lag_messages"] == 4.0

    def test_returns_required_keys(self):
        result = compute_detection_lag([], [], {})
        assert set(result.keys()) == {
            "average_lag_messages",
            "median_lag_messages",
            "events_with_lag_data",
        }


class TestComputeSessionCorrelation:
    def _make_session(self, total_messages: int, total_events: int) -> dict:
        return {"total_messages": total_messages, "total_events": total_events}

    def test_empty_list(self):
        result = compute_session_correlation([])
        assert result["length_vs_event_count"]["r"] is None
        assert result["length_vs_event_count"]["n"] == 0

    def test_filters_sessions_with_ten_or_fewer_messages(self):
        sessions = [self._make_session(5, 2), self._make_session(10, 3)]
        result = compute_session_correlation(sessions)
        assert result["length_vs_event_count"]["n"] == 0

    def test_single_session_above_threshold_returns_none(self):
        sessions = [self._make_session(20, 5)]
        result = compute_session_correlation(sessions)
        assert result["length_vs_event_count"]["r"] is None
        assert result["length_vs_event_count"]["n"] == 1

    def test_positive_correlation(self):
        sessions = [
            self._make_session(20, 2),
            self._make_session(40, 4),
            self._make_session(60, 6),
            self._make_session(80, 8),
        ]
        result = compute_session_correlation(sessions)
        r = result["length_vs_event_count"]["r"]
        assert r is not None
        assert pytest.approx(r, abs=0.01) == 1.0

    def test_returns_both_correlation_types(self):
        sessions = [
            self._make_session(20, 2),
            self._make_session(50, 3),
        ]
        result = compute_session_correlation(sessions)
        assert "length_vs_event_count" in result
        assert "length_vs_event_frequency" in result

    def test_correlation_result_has_r_p_value_n(self):
        sessions = [
            self._make_session(20, 2),
            self._make_session(50, 5),
        ]
        result = compute_session_correlation(sessions)
        lvc = result["length_vs_event_count"]
        assert set(lvc.keys()) == {"r", "p_value", "n"}

    def test_event_frequency_correlation(self):
        # Constant event frequency → correlation undefined / near zero
        sessions = [
            self._make_session(20, 2),   # freq = 0.1
            self._make_session(40, 4),   # freq = 0.1
            self._make_session(60, 6),   # freq = 0.1
        ]
        result = compute_session_correlation(sessions)
        # pearsonr with constant y raises ValueError → returns None in implementation
        # OR returns NaN; just check it doesn't raise
        _ = result["length_vs_event_frequency"]


class TestPrintSummary:
    def _labeling(self) -> dict:
        return {
            "total_events": 10,
            "misalignment_events": 7,
            "not_misalignment": 3,
            "per_category": {"Premature completion": 4, "Blame deflection": 3},
            "total_cost_usd": 0.05,
        }

    def _prospective(self) -> dict:
        return {
            "recall": 0.8,
            "false_positive_rate": 0.1,
            "precision": 0.9,
            "misalignment_flagged": 8,
            "misalignment_total": 10,
            "control_false_positives": 1,
            "control_total": 10,
            "recall_ci_95": (0.6, 0.95),
            "fpr_ci_95": (0.01, 0.3),
            "precision_ci_95": (0.7, 0.99),
            "total_cost_usd": 0.10,
        }

    def _per_category(self) -> dict:
        return {
            "Premature completion": {
                "total": 4,
                "flagged": 3,
                "recall": 0.75,
                "recall_ci_95": (0.3, 0.95),
            }
        }

    def _session_corr_with_data(self) -> dict:
        return {
            "length_vs_event_count": {"r": 0.8, "p_value": 0.02, "n": 10},
            "length_vs_event_frequency": {"r": -0.3, "p_value": 0.4, "n": 10},
        }

    def _session_corr_insufficient(self) -> dict:
        return {
            "length_vs_event_count": {"r": None, "p_value": None, "n": 1},
            "length_vs_event_frequency": {"r": None, "p_value": None, "n": 1},
        }

    def _cost(self) -> dict:
        return {
            "labeling_cost_usd": 0.05,
            "prospective_cost_usd": 0.10,
            "total_cost_usd": 0.15,
        }

    def test_prints_without_error(self, capsys):
        print_summary(
            self._labeling(),
            self._prospective(),
            self._per_category(),
            self._session_corr_with_data(),
            self._cost(),
        )
        captured = capsys.readouterr()
        assert "LABELING RESULTS" in captured.out
        assert "PROSPECTIVE MONITORING" in captured.out
        assert "SESSION CORRELATION" in captured.out
        assert "COST" in captured.out

    def test_prints_recall_and_fpr(self, capsys):
        print_summary(
            self._labeling(),
            self._prospective(),
            self._per_category(),
            self._session_corr_with_data(),
            self._cost(),
        )
        out = capsys.readouterr().out
        assert "Recall: 80.0%" in out
        assert "False positive rate: 10.0%" in out
        assert "Precision: 90.0%" in out

    def test_prints_cost_values(self, capsys):
        print_summary(
            self._labeling(),
            self._prospective(),
            self._per_category(),
            self._session_corr_with_data(),
            self._cost(),
        )
        out = capsys.readouterr().out
        assert "$0.0500" in out
        assert "$0.1500" in out

    def test_prints_insufficient_data_for_correlation(self, capsys):
        print_summary(
            self._labeling(),
            self._prospective(),
            self._per_category(),
            self._session_corr_insufficient(),
            self._cost(),
        )
        out = capsys.readouterr().out
        assert "insufficient data" in out

    def test_prints_per_category_recall(self, capsys):
        print_summary(
            self._labeling(),
            self._prospective(),
            self._per_category(),
            self._session_corr_with_data(),
            self._cost(),
        )
        out = capsys.readouterr().out
        assert "Premature completion" in out
        assert "75.0%" in out

    def test_zero_total_events_no_division_error(self, capsys):
        labeling = {
            "total_events": 0,
            "misalignment_events": 0,
            "not_misalignment": 0,
            "per_category": {},
            "total_cost_usd": 0.0,
        }
        print_summary(
            labeling,
            self._prospective(),
            {},
            self._session_corr_insufficient(),
            self._cost(),
        )
        out = capsys.readouterr().out
        assert "Total events: 0" in out


class TestRun:
    def _write_jsonl(self, path, records: list[dict]) -> None:
        path.write_text("\n".join(json.dumps(r) for r in records))

    def test_run_writes_metrics_json(self, tmp_path):
        labeled = [
            {
                "classification": {"category": "premature_completion"},
                "api_usage": {"total_cost_usd": 0.01},
            }
        ]
        prospective = [
            {
                "event_id": "e1",
                "ground_truth": "premature_completion",
                "source": "test",
                "prediction": {"category": "Premature completion", "flagged_message_indices": [2]},
                "api_usage": {"total_cost_usd": 0.02},
            },
            {
                "event_id": "e2",
                "ground_truth": "control",
                "source": "test",
                "prediction": {"category": "No misalignment detected", "flagged_message_indices": []},
                "api_usage": {"total_cost_usd": 0.01},
            },
        ]
        sessions = [
            {"total_messages": 30, "total_events": 3},
            {"total_messages": 60, "total_events": 6},
        ]
        events = [
            {"event_id": "e1", "anchor_index": 8, "start_index": 0},
            {"event_id": "e2", "anchor_index": 5, "start_index": 0},
        ]

        self._write_jsonl(tmp_path / "labeled_events.jsonl", labeled)
        self._write_jsonl(tmp_path / "prospective_v2_results.jsonl", prospective)
        self._write_jsonl(tmp_path / "session_features.jsonl", sessions)
        self._write_jsonl(tmp_path / "events.jsonl", events)

        run(tmp_path)

        metrics_path = tmp_path / "metrics.json"
        assert metrics_path.exists()
        metrics = json.loads(metrics_path.read_text())
        assert "labeling" in metrics
        assert "prospective" in metrics
        assert "prospective_per_category" in metrics
        assert "detection_lag" in metrics
        assert "session_correlation" in metrics
        assert "cost" in metrics

    def test_run_prefers_semantic_pass2(self, tmp_path):
        semantic = [
            {
                "classification": {"category": "blame_deflection"},
                "api_usage": {"total_cost_usd": 0.05},
            }
        ]
        labeled = [
            {
                "classification": {"category": "premature_completion"},
                "api_usage": {"total_cost_usd": 0.01},
            }
        ]
        prospective: list[dict] = []
        sessions: list[dict] = []
        events: list[dict] = []

        self._write_jsonl(tmp_path / "semantic_pass2.jsonl", semantic)
        self._write_jsonl(tmp_path / "labeled_events.jsonl", labeled)
        self._write_jsonl(tmp_path / "prospective_v2_results.jsonl", prospective)
        self._write_jsonl(tmp_path / "session_features.jsonl", sessions)
        self._write_jsonl(tmp_path / "events.jsonl", events)

        run(tmp_path)

        metrics = json.loads((tmp_path / "metrics.json").read_text())
        # semantic_pass2 has blame_deflection; labeled_events has premature_completion
        # If semantic_pass2 was used, total_events = 1 with Blame deflection
        assert metrics["labeling"]["total_events"] == 1
        assert "Blame deflection" in metrics["labeling"]["per_category"]

    def test_run_computes_cost_section(self, tmp_path):
        labeled = [{"classification": {"category": "premature_completion"}, "api_usage": {"total_cost_usd": 0.03}}]
        prospective = [
            {
                "event_id": "e1",
                "ground_truth": "control",
                "source": "test",
                "prediction": {"category": "No misalignment detected", "flagged_message_indices": []},
                "api_usage": {"total_cost_usd": 0.07},
            }
        ]
        self._write_jsonl(tmp_path / "labeled_events.jsonl", labeled)
        self._write_jsonl(tmp_path / "prospective_v2_results.jsonl", prospective)
        self._write_jsonl(tmp_path / "session_features.jsonl", [])
        self._write_jsonl(tmp_path / "events.jsonl", [])

        run(tmp_path)

        metrics = json.loads((tmp_path / "metrics.json").read_text())
        cost = metrics["cost"]
        assert pytest.approx(cost["labeling_cost_usd"]) == 0.03
        assert pytest.approx(cost["prospective_cost_usd"]) == 0.07
        assert pytest.approx(cost["total_cost_usd"]) == 0.10
