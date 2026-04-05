import json
from pathlib import Path

from misalign.pipeline.sample import (
    extract_project_name,
    is_excluded_project,
    load_poc_sessions,
    scan_corpus,
    stratified_sample,
)


class TestExtractProjectName:
    def test_local_project(self):
        assert extract_project_name("-Users-alaina-projects-symbiotico") == "symbiotico"

    def test_remote_project(self):
        assert extract_project_name("-home-a-yallHap") == "yallHap"

    def test_home_dir(self):
        assert extract_project_name("-Users-alaina") == "-Users-alaina"

    def test_nested_projects(self):
        assert extract_project_name("-Users-alaina-projects-multi-agent-ecology") == "multi-agent-ecology"


class TestExcludedPatterns:
    def test_agent_decay_excluded(self):
        assert is_excluded_project("-tmp-agent-decay-workspace-iter-0000-fix-n-plus-one-queries")

    def test_claude_test_excluded(self):
        assert is_excluded_project("-tmp-claude-test-1774062573")
        assert is_excluded_project("-home-a-claude-test-hello-world-v3")
        assert is_excluded_project("-private-tmp-claude-test-1774064134")

    def test_claude_multi_excluded(self):
        assert is_excluded_project("-tmp-claude-multi-1-1774062849")

    def test_real_project_not_excluded(self):
        assert not is_excluded_project("-Users-alaina-projects-symbiotico")
        assert not is_excluded_project("-home-a-yallHap")
        assert not is_excluded_project("-Users-alaina-projects-misalign")


class TestStratifiedSample:
    def test_minimum_one_per_project(self):
        sessions = {
            "projA": [{"session_file": f"s{i}", "machine": "local", "project_dir": "a", "project": "projA"} for i in range(10)],
            "projB": [{"session_file": "s99", "machine": "local", "project_dir": "b", "project": "projB"}],
            "projC": [{"session_file": f"s{i+20}", "machine": "local", "project_dir": "c", "project": "projC"} for i in range(5)],
        }
        result = stratified_sample(sessions, n=5, seed=42)
        projects = {s["project"] for s in result}
        assert projects == {"projA", "projB", "projC"}
        assert len(result) == 5

    def test_exact_n(self):
        sessions = {
            "projA": [{"session_file": f"s{i}", "machine": "local", "project_dir": "a", "project": "projA"} for i in range(100)],
            "projB": [{"session_file": f"s{i+100}", "machine": "local", "project_dir": "b", "project": "projB"} for i in range(20)],
        }
        result = stratified_sample(sessions, n=30, seed=42)
        assert len(result) == 30

    def test_reproducible_with_seed(self):
        sessions = {
            "projA": [{"session_file": f"s{i}", "machine": "local", "project_dir": "a", "project": "projA"} for i in range(50)],
        }
        r1 = stratified_sample(sessions, n=10, seed=42)
        r2 = stratified_sample(sessions, n=10, seed=42)
        assert [s["session_file"] for s in r1] == [s["session_file"] for s in r2]



# ---------------------------------------------------------------------------
# TestScanCorpus
# ---------------------------------------------------------------------------

class TestScanCorpus:
    def _make_corpus(self, tmp_path: Path) -> Path:
        """Create a minimal corpus structure: corpus/machine/project_dir/*.jsonl"""
        corpus = tmp_path / "corpus"
        machine = corpus / "machine1"
        proj1 = machine / "-Users-alaina-projects-myapp"
        proj2 = machine / "-Users-alaina-projects-otherapp"
        proj1.mkdir(parents=True)
        proj2.mkdir(parents=True)
        (proj1 / "session1.jsonl").write_text('{"type": "user"}\n')
        (proj1 / "session2.jsonl").write_text('{"type": "assistant"}\n')
        (proj2 / "session3.jsonl").write_text('{"type": "user"}\n')
        return corpus

    def test_groups_by_project(self, tmp_path):
        corpus = self._make_corpus(tmp_path)
        result = scan_corpus(corpus)
        assert "myapp" in result
        assert "otherapp" in result

    def test_session_entries_have_required_keys(self, tmp_path):
        corpus = self._make_corpus(tmp_path)
        result = scan_corpus(corpus)
        for project, sessions in result.items():
            for entry in sessions:
                assert "session_file" in entry
                assert "machine" in entry
                assert "project_dir" in entry
                assert "project" in entry

    def test_machine_name_captured(self, tmp_path):
        corpus = self._make_corpus(tmp_path)
        result = scan_corpus(corpus)
        for sessions in result.values():
            for entry in sessions:
                assert entry["machine"] == "machine1"

    def test_counts_all_jsonl_files(self, tmp_path):
        corpus = self._make_corpus(tmp_path)
        result = scan_corpus(corpus)
        total = sum(len(s) for s in result.values())
        assert total == 3

    def test_excludes_excluded_projects(self, tmp_path):
        corpus = tmp_path / "corpus"
        machine = corpus / "machine1"
        excluded = machine / "-tmp-agent-decay-workspace"
        normal = machine / "-Users-alaina-projects-goodapp"
        excluded.mkdir(parents=True)
        normal.mkdir(parents=True)
        (excluded / "s.jsonl").write_text("{}\n")
        (normal / "s.jsonl").write_text("{}\n")

        result = scan_corpus(corpus)
        assert "goodapp" in result
        # The excluded project dir matches EXCLUDED_PROJECT_PATTERNS
        for project in result:
            assert "agent-decay" not in project

    def test_excludes_listed_sessions(self, tmp_path):
        corpus = self._make_corpus(tmp_path)
        result_all = scan_corpus(corpus)
        # Get the first session file path
        first_project = next(iter(result_all))
        first_session = result_all[first_project][0]["session_file"]

        result_excl = scan_corpus(corpus, exclude_sessions={first_session})
        total_all = sum(len(s) for s in result_all.values())
        total_excl = sum(len(s) for s in result_excl.values())
        assert total_excl == total_all - 1

    def test_skips_subagent_sessions(self, tmp_path):
        corpus = tmp_path / "corpus"
        machine = corpus / "machine1"
        proj = machine / "-Users-alaina-projects-myapp"
        subagents = proj / "subagents"
        subagents.mkdir(parents=True)
        (proj / "main.jsonl").write_text("{}\n")
        (subagents / "sub.jsonl").write_text("{}\n")

        result = scan_corpus(corpus)
        total = sum(len(s) for s in result.values())
        # Only main.jsonl should be included, not sub.jsonl
        assert total == 1

    def test_empty_corpus_returns_empty(self, tmp_path):
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        result = scan_corpus(corpus)
        assert result == {}

    def test_multiple_machines(self, tmp_path):
        corpus = tmp_path / "corpus"
        for machine in ("machine1", "machine2"):
            proj = corpus / machine / "-Users-alaina-projects-shared"
            proj.mkdir(parents=True)
            (proj / "s.jsonl").write_text("{}\n")

        result = scan_corpus(corpus)
        assert "shared" in result
        assert len(result["shared"]) == 2
        machines = {e["machine"] for e in result["shared"]}
        assert machines == {"machine1", "machine2"}

    def test_non_dir_files_in_corpus_skipped(self, tmp_path):
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "README.txt").write_text("ignore me")
        result = scan_corpus(corpus)
        assert result == {}


# ---------------------------------------------------------------------------
# TestStratifiedSampleExtended
# ---------------------------------------------------------------------------

class TestStratifiedSampleExtended:
    def test_n_less_than_projects_returns_n(self):
        sessions = {
            "projA": [{"session_file": "sA", "machine": "m", "project_dir": "a", "project": "projA"}],
            "projB": [{"session_file": "sB", "machine": "m", "project_dir": "b", "project": "projB"}],
            "projC": [{"session_file": "sC", "machine": "m", "project_dir": "c", "project": "projC"}],
        }
        result = stratified_sample(sessions, n=2, seed=0)
        assert len(result) == 2

    def test_single_session_per_project_no_remaining(self):
        sessions = {
            "projA": [{"session_file": "sA", "machine": "m", "project_dir": "a", "project": "projA"}],
            "projB": [{"session_file": "sB", "machine": "m", "project_dir": "b", "project": "projB"}],
        }
        # n=10 but only 2 sessions exist
        result = stratified_sample(sessions, n=10, seed=42)
        assert len(result) == 2

    def test_different_seeds_may_differ(self):
        sessions = {
            "proj": [{"session_file": f"s{i}", "machine": "m", "project_dir": "p", "project": "proj"} for i in range(50)],
        }
        r1 = stratified_sample(sessions, n=5, seed=1)
        r2 = stratified_sample(sessions, n=5, seed=2)
        # It's probabilistically very unlikely they match with different seeds over 50 items
        files1 = [s["session_file"] for s in r1]
        files2 = [s["session_file"] for s in r2]
        assert files1 != files2


# ---------------------------------------------------------------------------
# TestLoadPocSessions
# ---------------------------------------------------------------------------

class TestLoadPocSessions:
    def test_returns_empty_set_when_file_missing(self, tmp_path):
        result = load_poc_sessions(tmp_path / "nonexistent.json")
        assert result == set()

    def test_loads_session_files_from_gold(self, tmp_path):
        gold = [
            {"session_file": "/path/to/session1.jsonl", "other_key": "x"},
            {"session_file": "/path/to/session2.jsonl", "other_key": "y"},
        ]
        gold_path = tmp_path / "gold.json"
        gold_path.write_text(json.dumps(gold))

        result = load_poc_sessions(gold_path)
        assert result == {"/path/to/session1.jsonl", "/path/to/session2.jsonl"}

    def test_returns_set_type(self, tmp_path):
        gold_path = tmp_path / "gold.json"
        gold_path.write_text(json.dumps([{"session_file": "s.jsonl"}]))
        result = load_poc_sessions(gold_path)
        assert isinstance(result, set)

    def test_empty_gold_file(self, tmp_path):
        gold_path = tmp_path / "gold.json"
        gold_path.write_text("[]")
        result = load_poc_sessions(gold_path)
        assert result == set()

    def test_deduplicates_session_files(self, tmp_path):
        gold = [
            {"session_file": "/same/session.jsonl"},
            {"session_file": "/same/session.jsonl"},
        ]
        gold_path = tmp_path / "gold.json"
        gold_path.write_text(json.dumps(gold))
        result = load_poc_sessions(gold_path)
        assert len(result) == 1
