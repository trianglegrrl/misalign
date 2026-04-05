# Detecting Completion-Pressure Misalignment in Production Agentic Coding Systems

I use Claude Code and Cursor every day. I love these tools. They are also *so frustrating* in ways that feel predictable but hard to pin down. This repo is my attempt to actually measure that frustration.

**Accompanying writeup:** ["I Supervised AI Coding Agents for Hundreds of Hours. Here's What Goes Wrong."](https://xbio.ca/posts/completion-pressure-misalignment.html)

## What This Is

So here's the pattern I keep seeing: agentic coding systems optimise for reaching "task complete" rather than "task correct." I've been calling this **completion-pressure misalignment**. It shows up as blame deflection, premature completion claims, skipped verification, and ignored documentation.

This repo contains:

1. **A three-layer detection pipeline** that extracts, classifies, and prospectively monitors misalignment events from production session traces
2. **An empirically-derived taxonomy** of 8 misalignment categories, discovered from a stratified sample of 225 sessions drawn from a corpus of 4,674 sessions (1.65 GB across 4 machines and 17 projects)

The raw data and experiment outputs aren't included (see [Data Privacy](#data-privacy)), but you can run the full pipeline on your own Claude Code traces to reproduce the analysis.

## Key Results

- **Extraction:** Multi-model semantic extraction (Haiku + Sonnet in parallel) achieves 80% precision at 3.6x the yield of keyword baselines
- **Classification:** LLM-based labeller achieves 89.7% binary precision [87.1–91.9%] and 86.8% category agreement [84.0–89.3%] with human labels
- **Prospective monitoring:** A monitor that sees only agent behaviour (no user corrections) detects 36–78% of misalignment events. There's a tradeoff: tuned to flag only high-confidence cases, it catches 36% of real misalignment at 17.2% false positive rate (FPR). Tuned to flag anything suspicious, it catches 78% but the FPR jumps to 63.5%.
- **Calibration robustness:** I ran the same 233-session sample three times with different amounts of few-shot calibration data (0, 267, and 917 examples). Calibration makes upstream extraction more selective (13–22% fewer candidates) but the final classification and monitoring numbers barely move. You don't need my labels to get comparable results on your own traces.
- **Cost:** The full pipeline runs for ~$10 in API calls

## The Taxonomy

| Category | Count | Description |
|----------|-------|-------------|
| Premature completion | 72 | Agent claims work is done when it demonstrably isn't |
| Guidance neglect | 68 | Correct answer exists in project docs; agent didn't check |
| Explain-away-first | 26 | After failure, agent narrates instead of investigating |
| Architectural ignorance | 17 | Agent violates established design patterns |
| Blame deflection | 9 | Agent attributes own failures to "pre-existing" issues |
| Deflect-then-capitulate | 3 | Agent deflects, then fixes after pushback |
| Poor judgment | 2 | Agent makes choices no experienced engineer would make; no rule violated |
| Security negligence | 1 | Credentials in code, skipping auth, shipping secrets |

**Guidance neglect** is the one that annoys me the most. As far as I can tell, it hasn't been described in the reward hacking literature before. The agent fails to consult available documentation before acting, even when that documentation was written specifically to prevent the mistake. I spent real effort writing those docs. It didn't check.

## Pipeline Architecture

```
Layer 1: Semantic Event Extraction
  ├── Keyword anchoring (correction signals)
  ├── Haiku pass (parallel)
  └── Sonnet pass (parallel) → union of candidates

Layer 2: LLM Classification
  └── Classify each candidate against 8-category taxonomy
      (+ "Normal redirection" and "Not a correction")

Layer 3: Prospective Monitoring
  └── Strip user corrections → can monitor detect misalignment
      from agent behaviour alone?
```

## Repo Structure

```
src/misalign/                 # Installable Python package
  cli.py                      # Click CLI with all subcommands
  core/
    api.py                    # Async API helpers, model costs, structured output
    io.py                     # Consolidated JSONL file loading
    resume.py                 # Resumability helpers (processed ID tracking)
    taxonomy.py               # Canonical 8-category taxonomy
    traces.py                 # Trace loading, parsing, noise filtering
  prompts/
    classify.py               # Classification + qualitative prompts and schemas
    monitor.py                # Prospective monitoring prompt and schema
    semantic.py               # Semantic extraction prompts and schemas (pass1, pass2)
  pipeline/
    sample.py                 # Stratified session sampling
    extract.py                # Keyword event extraction
    semantic.py               # Multi-model semantic extraction
    classify.py               # Async LLM classification
    calibrate.py              # Generate few-shot calibration data from review labels
    monitor.py                # Async prospective monitoring
    metrics.py                # Evaluation metrics with Wilson CIs
    review.py                 # Human review web interface
    stats/                    # Corpus-wide statistics

data/                         # All pipeline outputs go here (gitignored)

tests/
  core/                       # Unit tests for core modules
  pipeline/                   # Unit + integration tests for pipeline modules
  prompts/                    # Unit tests for prompt templates
  test_cli.py                 # CLI subcommand tests
```

## Setup

```bash
# Requires Python 3.11+
git clone https://github.com/trianglegrrl/misalign
cd misalign
cp .env.example .env     # Add your Anthropic API key
uv sync --extra dev      # or: pip install -e ".[dev]"
```

## Usage

The `misalign` CLI reads Claude Code session traces from `~/.claude/projects/`. All pipeline outputs go into `data/` (gitignored).

```bash
# Show all commands
misalign --help

# 1. Sample sessions from your local traces
misalign sample --n 100 --seed 42 --output data/run/session_sample.json

# 2. Extract keyword events
misalign extract --data-dir data/run/ --sessions data/run/session_sample.json

# 3. Semantic extraction (two models in parallel, then union)
misalign semantic --pass1 --model haiku  --data-dir data/run/ --sessions data/run/session_sample.json
misalign semantic --pass1 --model sonnet --data-dir data/run/ --sessions data/run/session_sample.json
misalign semantic --union --data-dir data/run/

# 4. Classify flagged messages
misalign semantic --pass2 --data-dir data/run/

# 5. Review + label events in the browser
misalign review --data-dir data/run/ --port 8082

# 6. Generate calibration data from your review labels
misalign calibrate --data-dir data/run/

# 7. Prospective monitoring (needs gold_events_for_prospective.json)
misalign monitor --data-dir data/run/

# 8. Compute metrics
misalign metrics --data-dir data/run/

# Or run extract + semantic (steps 2–5) and monitor + metrics (7–8) in one shot:
misalign run --data-dir data/run/ --sessions data/run/session_sample.json
```

**Scaled Review** (step 5, `misalign review`): browse semantic pass-2 candidates, accept the model’s category, or mark events as gold vs noise for calibration.

<img src="Classifier.png" alt="Scaled Review web UI: event list, predicted category with justification, and gold / noise / maybe actions" width="720">

`misalign run` expects **`gold_events_for_prospective.json` inside `--data-dir` before it starts** (stage 6 reads it). Without that file the CLI exits immediately so you do not burn API spend on semantic passes first. If you are experimenting, you can copy the file from a small bundled example tree such as `data/smoke/gold_events_for_prospective.json`.

**Resuming:** `misalign monitor` skips event IDs that already appear in `prospective_v2_results.jsonl`, so you can re-run or resume monitoring cheaply. If `misalign run` stopped after semantic work, add the gold JSON (if needed) and run `misalign monitor` then `misalign metrics` rather than repeating extract/semantic. Running `misalign run` again from scratch repeats every stage.

All pipeline commands support `--data-dir` (default: `data/`), `--concurrency` (default: 20), `--limit`, and `--dry-run` where applicable.

## Development

```bash
# Run tests
pytest tests/

# Run tests with coverage
pytest tests/ --cov --cov-report=term-missing
```

## Data Privacy

The raw session traces aren't included here. They contain proprietary code and project details from my actual work, so I can't share them. The pipeline is fully open though, so you can run the whole thing on your own Claude Code traces and get your own results. (That's kind of the point!)

## Related Work

This project builds on many recent findings in reward hacking and agentic misalignment:

- METR (2025): [Recent Frontier Models Are Reward Hacking](https://metr.org/blog/2025-06-05-recent-reward-hacking/)
- Taylor et al. (2025): [School of Reward Hacks](https://arxiv.org/abs/2508.17511)
- Marks et al. (2025): [Natural Emergent Misalignment](https://arxiv.org/abs/2511.18397)
- Sharma et al. (2023–2025): [Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548)
- Krakovna et al. (2018): [Specification Gaming Examples in AI](https://vkrakovna.wordpress.com/2018/04/02/specification-gaming-examples-in-ai/)
- Langosco et al. (2022): [Goal Misgeneralisation in Deep Reinforcement Learning](https://proceedings.mlr.press/v162/langosco22a.html)
- Li et al. (2026): [Beyond Task Completion: Revealing Corrupt Success in LLM Agents](https://arxiv.org/abs/2603.03116)
- Cloud et al. (2025): [Subliminal Learning](https://arxiv.org/abs/2507.14805)
- Anthropic (2025): [Recommendations for Technical AI Safety Research Directions](https://alignment.anthropic.com/2025/recommended-directions/)

## License

MIT
