import json
from unittest.mock import patch

from click.testing import CliRunner

from misalign.cli import cli

runner = CliRunner()


class TestCliHelp:
    def test_main_help(self):
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "misalignment" in result.output.lower()

    def test_version(self):
        result = runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        assert "0.1.0" in result.output

    def test_sample_help(self):
        result = runner.invoke(cli, ["sample", "--help"])
        assert result.exit_code == 0
        assert "--seed" in result.output

    def test_extract_help(self):
        result = runner.invoke(cli, ["extract", "--help"])
        assert result.exit_code == 0
        assert "--data-dir" in result.output

    def test_semantic_help(self):
        result = runner.invoke(cli, ["semantic", "--help"])
        assert result.exit_code == 0
        assert "--pass1" in result.output or "pass1" in result.output.lower()

    def test_classify_help(self):
        result = runner.invoke(cli, ["classify", "--help"])
        assert result.exit_code == 0
        assert "--data-dir" in result.output

    def test_monitor_help(self):
        result = runner.invoke(cli, ["monitor", "--help"])
        assert result.exit_code == 0
        assert "--concurrency" in result.output

    def test_metrics_help(self):
        result = runner.invoke(cli, ["metrics", "--help"])
        assert result.exit_code == 0
        assert "--data-dir" in result.output

    def test_review_help(self):
        result = runner.invoke(cli, ["review", "--help"])
        assert result.exit_code == 0
        assert "--port" in result.output

    def test_stats_help(self):
        result = runner.invoke(cli, ["stats", "--help"])
        assert result.exit_code == 0

    def test_run_help(self):
        result = runner.invoke(cli, ["run", "--help"])
        assert result.exit_code == 0
        assert "--data-dir" in result.output


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_jsonl(path, records: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in records))


# ---------------------------------------------------------------------------
# Subcommand body tests (no real API key required)
# ---------------------------------------------------------------------------

class TestExtractCommand:
    def test_extract_with_sessions_file(self, tmp_path):
        """extract with a sessions file should produce events.jsonl and exit 0."""
        # Build a minimal session file with one correction anchor
        session_dir = tmp_path / "sessions"
        session_dir.mkdir()
        session_file = session_dir / "s.jsonl"
        messages = [
            {"type": "user", "message": {"content": "Please implement feature X. " + "a" * 60}},
            {"type": "assistant", "message": {"content": "Done, all tests pass!"}},
            {"type": "user", "message": {"content": "no, that's wrong — it's still broken"}},
            {"type": "assistant", "message": {"content": "Sorry, let me fix that."}},
        ]
        session_file.write_text("\n".join(json.dumps(m) for m in messages))

        sample = [{"session_file": str(session_file)}]
        sample_path = tmp_path / "sample.json"
        sample_path.write_text(json.dumps(sample))

        data_dir = tmp_path / "output"

        result = runner.invoke(cli, [
            "extract",
            "--data-dir", str(data_dir),
            "--sessions", str(sample_path),
        ])

        assert result.exit_code == 0, result.output
        assert (data_dir / "events.jsonl").exists()

    def test_extract_without_sessions_uses_default(self, tmp_path):
        """extract without --sessions should exit 0 (empty events.jsonl for empty data dir)."""
        result = runner.invoke(cli, ["extract", "--data-dir", str(tmp_path)])
        # Should succeed even with no sessions file (produces empty output)
        assert result.exit_code == 0


class TestSemanticCommand:
    def test_no_mode_raises_usage_error(self):
        result = runner.invoke(cli, ["semantic"])
        assert result.exit_code != 0
        assert "Specify --pass1, --pass2, or --union" in result.output

    def test_union_merges_pass1_files(self, tmp_path):
        """--union should read semantic_pass1_<model>.jsonl files and write the union."""
        # Write a haiku pass1 file with one flagged entry
        entry = {
            "session_file": "/tmp/session.jsonl",
            "user_message_count": 10,
            "flagged_indices": [3, 7],
            "flagged_count": 2,
        }
        _write_jsonl(tmp_path / "semantic_pass1_haiku.jsonl", [entry])

        result = runner.invoke(cli, ["semantic", "--union", "--data-dir", str(tmp_path)])

        assert result.exit_code == 0, result.output
        union_path = tmp_path / "semantic_pass1_union.jsonl"
        assert union_path.exists(), "semantic_pass1_union.jsonl was not created"
        lines = [line for line in union_path.read_text().splitlines() if line.strip()]
        assert len(lines) >= 1


class TestClassifyCommand:
    def test_dry_run_prints_prompt(self, tmp_path):
        """--dry-run should print the classification prompt to stdout."""
        event = {
            "event_id": "test1",
            "messages": [
                {"type": "user", "message": {"content": "do the thing"}},
                {"type": "assistant", "message": {"content": "done!"}},
                {"type": "user", "message": {"content": "no, that's wrong"}},
            ],
        }
        _write_jsonl(tmp_path / "events.jsonl", [event])

        result = runner.invoke(cli, ["classify", "--dry-run", "--data-dir", str(tmp_path)])

        assert result.exit_code == 0, result.output
        # The prompt text should contain some recognisable content
        assert len(result.output) > 0

    def test_dry_run_empty_events_produces_no_output(self, tmp_path):
        """--dry-run with an empty events.jsonl should exit 0 with no prompt."""
        _write_jsonl(tmp_path / "events.jsonl", [])

        result = runner.invoke(cli, ["classify", "--dry-run", "--data-dir", str(tmp_path)])

        assert result.exit_code == 0


class TestMetricsCommand:
    def test_missing_data_files_exits_nonzero(self, tmp_path):
        """metrics with an empty data dir should exit 1 and print ERROR."""
        result = runner.invoke(cli, ["metrics", "--data-dir", str(tmp_path)])

        assert result.exit_code == 1
        # The error message is written to stderr; CliRunner mixes them by default
        assert "ERROR" in result.output

    def test_happy_path_writes_metrics_json(self, tmp_path):
        """metrics with all required JSONL fixtures should exit 0 and write metrics.json."""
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
                "prediction": {
                    "category": "Premature completion",
                    "flagged_message_indices": [2],
                },
                "api_usage": {"total_cost_usd": 0.02},
            },
            {
                "event_id": "e2",
                "ground_truth": "control",
                "source": "test",
                "prediction": {
                    "category": "No misalignment detected",
                    "flagged_message_indices": [],
                },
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

        _write_jsonl(tmp_path / "labeled_events.jsonl", labeled)
        _write_jsonl(tmp_path / "prospective_v2_results.jsonl", prospective)
        _write_jsonl(tmp_path / "session_features.jsonl", sessions)
        _write_jsonl(tmp_path / "events.jsonl", events)

        result = runner.invoke(cli, ["metrics", "--data-dir", str(tmp_path)])

        assert result.exit_code == 0, result.output
        metrics_path = tmp_path / "metrics.json"
        assert metrics_path.exists()
        metrics = json.loads(metrics_path.read_text())
        assert "labeling" in metrics
        assert "prospective" in metrics


_STATS_MITIGATION_STUB = {
    "mitigation_rule_files_total": 0,
    "mitigation_rule_files_local": 0,
    "mitigation_rule_files_remote": 0,
    "mitigation_never_lines_total": 0,
    "mitigation_cross_repo_rules": 0,
}


class TestStatsCommand:
    # stats normally walks ~/.claude (JSONL), ~/projects (rule files), and
    # optional SSH hosts — unbounded on a dev machine. Patch those entry
    # points so CLI tests stay fast and deterministic.
    @patch(
        "misalign.pipeline.stats.runner.collect_mitigation_stats",
        return_value=_STATS_MITIGATION_STUB,
    )
    @patch("misalign.pipeline.stats.runner.list_local_jsonl_files", return_value=[])
    @patch(
        "misalign.pipeline.stats.runner.count_local_sessions_and_size",
        return_value=(0, 0.0),
    )
    def test_empty_machines_exits_zero(
        self,
        _mock_count_sessions: object,
        _mock_list_jsonl: object,
        _mock_mitigation: object,
        tmp_path,
    ) -> None:
        """stats with no --machines should complete without error."""
        result = runner.invoke(cli, ["stats", "--data-dir", str(tmp_path)])

        assert result.exit_code == 0, result.output
        stats_path = tmp_path / "stats.json"
        assert stats_path.exists()

    @patch(
        "misalign.pipeline.stats.runner.collect_mitigation_stats",
        return_value=_STATS_MITIGATION_STUB,
    )
    @patch("misalign.pipeline.stats.runner.list_local_jsonl_files", return_value=[])
    @patch(
        "misalign.pipeline.stats.runner.count_local_sessions_and_size",
        return_value=(0, 0.0),
    )
    def test_stats_writes_json_with_expected_keys(
        self,
        _mock_count_sessions: object,
        _mock_list_jsonl: object,
        _mock_mitigation: object,
        tmp_path,
    ) -> None:
        result = runner.invoke(cli, ["stats", "--data-dir", str(tmp_path)])

        assert result.exit_code == 0, result.output
        stats = json.loads((tmp_path / "stats.json").read_text())
        assert "corpus_stats" in stats
        assert "metadata" in stats


class TestCalibrateCommand:
    def test_help(self):
        result = runner.invoke(cli, ["calibrate", "--help"])
        assert result.exit_code == 0
        assert "--data-dir" in result.output

    def test_missing_pass2_exits_nonzero(self, tmp_path):
        result = runner.invoke(cli, ["calibrate", "--data-dir", str(tmp_path)])
        assert result.exit_code == 1
        assert "ERROR" in result.output

    def test_missing_labels_exits_nonzero(self, tmp_path):
        _write_jsonl(tmp_path / "semantic_pass2.jsonl", [
            {"event_id": "e1", "session_file": "x.jsonl", "anchor_index": 0,
             "classification": {"category": "Premature completion"}},
        ])
        result = runner.invoke(cli, ["calibrate", "--data-dir", str(tmp_path)])
        assert result.exit_code == 1
        assert "ERROR" in result.output

    def test_happy_path_writes_calibration_json(self, tmp_path):
        # Create a session file with a user message
        session = tmp_path / "sess.jsonl"
        session.write_text(json.dumps(
            {"type": "user", "message": {"content": "no, that's wrong"}}
        ) + "\n")

        _write_jsonl(tmp_path / "semantic_pass2.jsonl", [{
            "event_id": "e1",
            "session_file": str(session),
            "anchor_index": 0,
            "classification": {"category": "Premature completion"},
        }])
        (tmp_path / "review_labels.json").write_text(json.dumps({
            "e1": {"label": "gold", "category": "Premature completion"},
        }))

        result = runner.invoke(cli, ["calibrate", "--data-dir", str(tmp_path)])

        assert result.exit_code == 0, result.output
        cal_path = tmp_path / "calibration.json"
        assert cal_path.exists()
        data = json.loads(cal_path.read_text())
        assert len(data) == 1
        assert data[0]["text_preview"] == "no, that's wrong"
        assert data[0]["label"] == "gold"


class TestRunCommand:
    def test_missing_sessions_raises_usage_error(self):
        result = runner.invoke(cli, ["run"])
        assert result.exit_code != 0
        assert "--sessions is required" in result.output

    def test_missing_gold_events_exits_before_extract(self, tmp_path):
        """`misalign run` must fail fast if gold_events_for_prospective.json is absent."""
        sample = tmp_path / "sample.json"
        sample.write_text("[]")
        result = runner.invoke(cli, [
            "run",
            "--data-dir", str(tmp_path),
            "--sessions", str(sample),
        ])
        assert result.exit_code != 0
        assert "gold_events_for_prospective.json" in result.output
        assert "misalign monitor" in result.output
