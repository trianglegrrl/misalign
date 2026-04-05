"""CLI entry point for misalign."""

import asyncio
import json
from pathlib import Path

import click
from dotenv import load_dotenv

# misalign.* imports live inside subcommands on purpose: module-level imports
# pull in the full pipeline (e.g. scipy, API client setup) and make
# `from misalign.cli import cli` expensive for tests and `misalign --help`.


@click.group()
@click.version_option(package_name="misalign")
def cli() -> None:
    """Detect completion-pressure misalignment in agentic coding traces."""
    load_dotenv()


# --- Shared option decorators ---

data_dir_option = click.option(
    "--data-dir", type=click.Path(), default="data",
    help="I/O directory (default: data/)",
)
sessions_option = click.option(
    "--sessions", type=click.Path(exists=True), default=None,
    help="Session sample JSON file",
)
concurrency_option = click.option(
    "--concurrency", type=int, default=20,
    help="Max concurrent API requests (default: 20)",
)
limit_option = click.option(
    "--limit", type=int, default=None,
    help="Process only first N items",
)
dry_run_option = click.option(
    "--dry-run", is_flag=True,
    help="Print first prompt without calling API",
)


# --- Subcommands ---

@cli.command()
@data_dir_option
@click.option("--n", type=int, default=290, help="Number of sessions to sample")
@click.option("--seed", type=int, default=42, help="Random seed")
@click.option("--corpus-dir", type=click.Path(exists=True), default=None, help="Corpus directory")
@click.option("--output", type=click.Path(), default=None, help="Output path (default: <data-dir>/scaled/session_sample.json)")
def sample(data_dir: str, n: int, seed: int, corpus_dir: str | None, output: str | None) -> None:
    """Stratified session sampling from consolidated corpus."""
    from misalign.pipeline.sample import scan_corpus, stratified_sample, load_poc_sessions, CORPUS_DIR
    corpus = Path(corpus_dir) if corpus_dir else CORPUS_DIR
    poc_sessions = load_poc_sessions(Path(data_dir) / "gold_events_for_prospective.json")
    projects = scan_corpus(corpus, exclude_sessions=poc_sessions)
    total = sum(len(s) for s in projects.values())
    click.echo(f"Found {total} sessions across {len(projects)} projects")
    result = stratified_sample(projects, n=n, seed=seed)
    out = Path(output) if output else Path(data_dir) / "scaled" / "session_sample.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    click.echo(f"Sampled {len(result)} sessions -> {out}")


@cli.command()
@data_dir_option
@sessions_option
def extract(data_dir: str, sessions: str | None) -> None:
    """Extract keyword-based events from session traces."""
    from misalign.pipeline.extract import run
    run(Path(data_dir), Path(sessions) if sessions else None)


@cli.command()
@click.option("--pass1", "mode", flag_value="pass1", help="Run Pass 1: identify corrections")
@click.option("--pass2", "mode", flag_value="pass2", help="Run Pass 2: classify corrections")
@click.option("--union", "mode", flag_value="union", help="Merge pass1 results from all models")
@click.option("--model", type=click.Choice(["haiku", "sonnet", "opus"]), default="haiku", help="Model to use")
@data_dir_option
@sessions_option
@concurrency_option
@limit_option
@dry_run_option
def semantic(mode: str | None, model: str, data_dir: str, sessions: str | None,
             concurrency: int, limit: int | None, dry_run: bool) -> None:
    """Multi-model semantic extraction (pass1, pass2, union)."""
    if not mode:
        raise click.UsageError("Specify --pass1, --pass2, or --union")
    from misalign.pipeline.semantic import run_pass1, run_pass2, run_union
    from misalign.core.api import get_async_client
    data = Path(data_dir)
    data.mkdir(parents=True, exist_ok=True)
    if mode == "union":
        run_union(data)
    elif mode == "pass1":
        aclient = get_async_client()
        asyncio.run(run_pass1(aclient, model, limit, dry_run, data,
                              Path(sessions) if sessions else None, concurrency))
    elif mode == "pass2":
        aclient = get_async_client()
        asyncio.run(run_pass2(aclient, model, limit, dry_run, data, concurrency))


@cli.command()
@data_dir_option
@concurrency_option
@limit_option
@dry_run_option
def classify(data_dir: str, concurrency: int, limit: int | None, dry_run: bool) -> None:
    """LLM classification of extracted events."""
    data = Path(data_dir)
    events_path = data / "events.jsonl"
    output_path = data / "labeled_events.jsonl"
    if dry_run:
        from misalign.core.io import load_jsonl
        from misalign.prompts.classify import build_classification_prompt
        from misalign.core.traces import format_message_for_prompt
        events = load_jsonl(events_path)
        if events:
            trace = "\n".join(format_message_for_prompt(m, i)
                              for i, m in enumerate(events[0]["messages"]))
            click.echo(build_classification_prompt(trace))
        return
    from misalign.pipeline.classify import run
    from misalign.core.api import get_async_client
    aclient = get_async_client()
    asyncio.run(run(aclient, events_path, output_path, concurrency=concurrency, limit=limit))


@cli.command()
@data_dir_option
@concurrency_option
@limit_option
@dry_run_option
def monitor(data_dir: str, concurrency: int, limit: int | None, dry_run: bool) -> None:
    """Run prospective monitoring on gold events."""
    from misalign.pipeline.monitor import run
    from misalign.core.api import get_async_client
    aclient = get_async_client()
    asyncio.run(run(aclient, Path(data_dir), concurrency=concurrency, limit=limit, dry_run=dry_run))


@cli.command()
@data_dir_option
def metrics(data_dir: str) -> None:
    """Compute evaluation metrics with confidence intervals."""
    from misalign.pipeline.metrics import run
    try:
        run(Path(data_dir))
    except FileNotFoundError as exc:
        click.echo(f"ERROR: {exc}", err=True)
        raise SystemExit(1) from exc


@cli.command()
@data_dir_option
@click.option("--port", type=int, default=8082, help="Port to serve on (default: 8082)")
def review(data_dir: str, port: int) -> None:
    """Launch the human review web interface."""
    from misalign.pipeline.review import run
    run(Path(data_dir), port)


@cli.command()
@data_dir_option
@click.option(
    "--machines", type=str, default="",
    help="Comma-separated machine specs: name:user@host:path,... (default: none)",
)
def stats(data_dir: str, machines: str) -> None:
    """Generate corpus-wide statistics."""
    from misalign.pipeline.stats.runner import run, parse_machines_spec
    machine_list = parse_machines_spec(machines) if machines else []
    run(machines=machine_list, data_dir=Path(data_dir))


@cli.command()
@data_dir_option
def calibrate(data_dir: str) -> None:
    """Generate calibration.json for few-shot prompt examples.

    Reads semantic_pass2.jsonl + review_labels.json and extracts text
    previews from session files. The output calibration.json is used
    by the semantic extraction prompts for few-shot examples.

    Requires: semantic_pass2.jsonl and review_labels.json in data-dir.
    """
    data = Path(data_dir)
    pass2_path = data / "semantic_pass2.jsonl"
    labels_path = data / "review_labels.json"

    if not pass2_path.exists():
        click.echo(f"ERROR: {pass2_path} not found. Run semantic --pass2 first.", err=True)
        raise SystemExit(1)
    if not labels_path.exists():
        click.echo(f"ERROR: {labels_path} not found. Run review and label events first.", err=True)
        raise SystemExit(1)

    labels = json.loads(labels_path.read_text())

    from misalign.pipeline.calibrate import build_calibration_data
    entries = build_calibration_data(pass2_path, labels)

    output_path = data / "calibration.json"
    output_path.write_text(json.dumps(entries, indent=2))

    gold_count = sum(1 for e in entries if e.get("label") == "gold")
    noise_count = sum(1 for e in entries if e.get("label") == "noise")
    click.echo(
        f"Wrote {len(entries)} calibration entries "
        f"({gold_count} gold, {noise_count} noise) -> {output_path}"
    )


@cli.command("run")
@data_dir_option
@sessions_option
@concurrency_option
def run_pipeline(data_dir: str, sessions: str | None, concurrency: int) -> None:
    """Run the full pipeline: extract -> semantic -> monitor -> metrics."""
    if not sessions:
        raise click.UsageError("--sessions is required for the full pipeline")
    sessions_path = Path(sessions)

    async def _run() -> None:
        data = Path(data_dir)
        data.mkdir(parents=True, exist_ok=True)
        sess = sessions_path

        gold_path = data / "gold_events_for_prospective.json"
        if not gold_path.is_file():
            raise click.UsageError(
                f"Missing {gold_path.name} under {data}. Stage 6 (monitor) needs this file before "
                "`misalign run` starts — copy one from a working tree (e.g. "
                f"`cp data/smoke/{gold_path.name} {data}/`) or reuse your labeled run. "
                "If you already finished extract + semantic elsewhere, add the file and run "
                "`misalign monitor` then `misalign metrics` instead of repeating those stages; "
                "monitor skips event IDs already in prospective_v2_results.jsonl."
            )

        click.echo("Stage 1: Keyword extraction...")
        from misalign.pipeline.extract import run as extract_run
        extract_run(data, sess)

        from misalign.pipeline.semantic import run_pass1, run_pass2, run_union
        from misalign.core.api import get_async_client
        aclient = get_async_client()

        click.echo("Stage 2: Semantic extraction (haiku pass1)...")
        await run_pass1(aclient, "haiku", None, False, data, sess, concurrency)

        click.echo("Stage 3: Semantic extraction (sonnet pass1)...")
        await run_pass1(aclient, "sonnet", None, False, data, sess, concurrency)

        click.echo("Stage 4: Union...")
        run_union(data)

        click.echo("Stage 5: Semantic pass2...")
        await run_pass2(aclient, "haiku", None, False, data, concurrency)

        click.echo(
            "Stage 6: Prospective monitoring "
            "(re-run `misalign monitor` later to resume; skips IDs in prospective_v2_results.jsonl)"
        )
        from misalign.pipeline.monitor import run as monitor_run
        await monitor_run(aclient, data, concurrency=concurrency)

        click.echo("Stage 7: Metrics...")
        from misalign.pipeline.metrics import run as metrics_run
        metrics_run(data)

        click.echo("Pipeline complete!")

    asyncio.run(_run())


if __name__ == "__main__":
    cli()
