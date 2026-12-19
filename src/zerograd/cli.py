"""Typer + Rich CLI for ZeroGrad: Mega-ICL scaling, live inference, whole-dataset auditing, repair & reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .audit import audit_dataset_whole_context
from .benchmark import (
    run_audit_and_repair_benchmark,
    run_multimillion_scale_benchmark,
    run_scaling_benchmark,
)
from .client import SavantClient
from .datasets import ABSTAIN_LABEL, load_custom_file
from .generate import evaluate_generative_icl, load_pair_file, run_generative_json_benchmark
from .icl import evaluate_many_shot_icl
from .report import build_html_report

app = typer.Typer(
    name="zerograd",
    help="Zero-Gradient Mega-In-Context Learning & Whole-Dataset Auditing Engine powered by SubQ Savant 1.4 (4M context).",
    no_args_is_help=True,
)
console = Console()


@app.command("predict")
def predict_cmd(
    train: Path = typer.Option(..., "--train", help="Path to labeled training CSV/JSONL file."),
    queries: Path = typer.Option(..., "--queries", help="Path to test/query CSV/JSONL file."),
    text_col: str = typer.Option("text", "--text-col", help="Text column name."),
    label_col: str = typer.Option("label", "--label-col", help="Label column name."),
    abstain: bool = typer.Option(True, "--abstain/--no-abstain", help="Enable calibrated ABSTAIN for OOD queries."),
    effort: str = typer.Option("low", "--effort", help="Savant reasoning effort: low | high | max."),
    batch_size: int = typer.Option(10, "--batch-size", help="Queries per prefix-cached call."),
    out: Optional[Path] = typer.Option(None, "--out", help="Optional JSON output path."),
) -> None:
    """Fit an entire raw training dataset into SubQ Savant 1.4's cached prefix and classify queries (0 gradient steps)."""
    train_rows = load_custom_file(train, text_col=text_col, label_col=label_col)
    query_rows = load_custom_file(queries, text_col=text_col, label_col=label_col)
    labels = sorted({ex.label for ex in train_rows if ex.label and ex.label != ABSTAIN_LABEL})

    client = SavantClient()
    res = evaluate_many_shot_icl(
        client,
        train_rows,
        query_rows,
        labels,
        allow_abstain=abstain,
        batch_size=batch_size,
        effort=effort,
        cache_tag="cli-predict",
    )

    table = Table(title=f"ZeroGrad Mega-ICL Predictions ({len(train_rows)} shots, {res['input_tokens']:,} tokens)")
    table.add_column("Query ID")
    table.add_column("Predicted Label", style="bold cyan")
    table.add_column("Gold Label")
    table.add_column("Text Preview")
    for p in res["predictions"][:25]:
        table.add_row(p["query_id"], p["pred"], p["gold"] or "-", p["text_preview"][:80])
    console.print(table)
    console.print(
        f"[green]Warm cache hit:[/green] {res['warm_cache_hit_pct']}% | "
        f"[green]Cold:[/green] {res['cold_elapsed_s']}s | [green]Warm:[/green] {res['warm_elapsed_s']}s | "
        f"[green]List cost:[/green] ${res['total_list_cost_usd']:.5f} (saved {res['cache_cost_savings_pct']}%)"
    )

    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        console.print(f"Saved predictions to {out}")


@app.command("scale")
def scale_cmd(
    dataset: str = typer.Option("clinc150", "--dataset", help="Built-in dataset: clinc150 | banking77 | newsgroups20."),
    shots: str = typer.Option("20,150,1500,15000", "--shots", help="Comma-separated shot counts."),
    opaque: bool = typer.Option(True, "--opaque/--real-labels", help="Use opaque class codes to prevent semantic shortcuts."),
    abstain: bool = typer.Option(True, "--abstain/--no-abstain", help="Include out-of-scope ABSTAIN queries."),
    n_in_scope: int = typer.Option(45, "--n-in-scope", help="Number of in-scope held-out test queries."),
    n_oos: int = typer.Option(15, "--n-oos", help="Number of OOS ABSTAIN test queries."),
    out: Path = typer.Option(Path("results/scaling_clinc150.json"), "--out", help="Output JSON artifact path."),
) -> None:
    """Run a reproducible Many-Shot ICL scaling curve vs matched RAG-20 & classical baselines."""
    client = SavantClient()
    shots_list = [int(x.strip()) for x in shots.split(",") if x.strip()]
    res = run_scaling_benchmark(
        client,
        dataset_name=dataset,
        shots_list=shots_list,
        opaque=opaque,
        allow_abstain=abstain,
        n_in_scope=n_in_scope,
        n_oos=n_oos,
        out_path=out,
    )
    console.print(f"[bold green]Saved scaling benchmark to {out}[/bold green] ({res['wall_time_s']}s)")


@app.command("scale-2m")
def scale_2m_cmd(
    budgets: str = typer.Option("10000,250000,1000000,2400000", "--budgets", help="Comma-separated token budgets."),
    opaque: bool = typer.Option(True, "--opaque/--real-labels", help="Use opaque topic codes T00..T19."),
    out: Path = typer.Option(Path("results/scale_2m_newsgroups20.json"), "--out", help="Output JSON artifact path."),
) -> None:
    """Run the 2M+ token multi-million-context scaling benchmark on 20 Newsgroups."""
    client = SavantClient()
    budget_list = [int(x.strip()) for x in budgets.split(",") if x.strip()]
    res = run_multimillion_scale_benchmark(
        client,
        target_token_budgets=budget_list,
        opaque=opaque,
        out_path=out,
    )
    console.print(f"[bold green]Saved 2M+ scale benchmark to {out}[/bold green] ({res['wall_time_s']}s)")


@app.command("audit")
def audit_cmd(
    train: Optional[Path] = typer.Option(None, "--train", help="Optional custom training CSV/JSONL to audit."),
    test: Optional[Path] = typer.Option(None, "--test", help="Optional held-out test CSV/JSONL for leakage check."),
    dataset: str = typer.Option("banking77", "--dataset", help="Built-in benchmark dataset if --train is omitted."),
    n_train: int = typer.Option(2500, "--n-train", help="Rows for built-in audit benchmark."),
    effort: str = typer.Option("high", "--effort", help="Savant reasoning effort."),
    out: Path = typer.Option(Path("results/audit_repair_banking77.json"), "--out", help="Output JSON artifact path."),
) -> None:
    """Audit a whole dataset for label noise, cross-row contradictions, and train/test leakage in one pass."""
    client = SavantClient()
    if train is not None:
        train_rows = load_custom_file(train)
        test_rows = load_custom_file(test) if test else None
        labels = sorted({ex.label for ex in train_rows if ex.label})
        res = audit_dataset_whole_context(
            client, train_rows, labels, test_examples=test_rows, effort=effort
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        console.print(
            f"[bold green]Audit complete[/bold green]: {len(res['label_errors'])} label errors, "
            f"{len(res['contradictions'])} contradictions, {len(res['train_test_leakage'])} leakage hits -> {out}"
        )
    else:
        res = run_audit_and_repair_benchmark(client, dataset_name=dataset, n_train=n_train, out_path=out)
        console.print(f"[bold green]Saved audit + repair benchmark to {out}[/bold green] ({res['wall_time_s']}s)")


@app.command("learn")
def learn_cmd(
    train: Path = typer.Option(..., "--train", help="Path to (input, output) CSV or JSONL training pairs."),
    queries: Path = typer.Option(..., "--queries", help="Path to new input CSV or JSONL queries."),
    input_col: str = typer.Option("input", "--input-col", help="Input column/key name."),
    output_col: str = typer.Option("output", "--output-col", help="Target output column/key name."),
    json_outputs: bool = typer.Option(True, "--json-outputs/--text-outputs", help="Whether outputs are structured JSON objects or free text."),
    effort: str = typer.Option("low", "--effort", help="Savant reasoning effort: low | high | max."),
    batch_size: int = typer.Option(10, "--batch-size", help="Queries per prefix-cached call."),
    out: Optional[Path] = typer.Option(None, "--out", help="Optional JSON output path."),
) -> None:
    """General-purpose Zero-Gradient Mega-ICL for ANY input->output task (JSON extraction, SQL/DSL, rewriting, regression)."""
    train_pairs = load_pair_file(train, input_col=input_col, output_col=output_col)
    query_pairs = load_pair_file(queries, input_col=input_col, output_col=output_col)
    client = SavantClient()
    res = evaluate_generative_icl(
        client,
        train_pairs,
        query_pairs,
        batch_size=batch_size,
        effort=effort,
        cache_tag="cli-learn",
        json_outputs=json_outputs,
    )

    table = Table(title=f"ZeroGrad General-Purpose Predictions ({len(train_pairs)} pairs, {res['input_tokens']:,} tokens)")
    table.add_column("Query ID")
    table.add_column("Input Preview")
    table.add_column("Predicted Output", style="bold cyan")
    for p in res["predictions"][:20]:
        pred_str = json.dumps(p["pred"], separators=(",", ":")) if isinstance(p["pred"], (dict, list)) else str(p["pred"])
        table.add_row(p["query_id"], p["input"][:60], pred_str[:90])
    console.print(table)
    if res["metrics"]:
        console.print(
            f"[green]Exact Match:[/green] {res['metrics']['exact_match_pct']}% | "
            f"[green]Field Accuracy:[/green] {res['metrics']['field_accuracy_pct']}% | "
            f"[green]Cache Hit:[/green] {res['warm_cache_hit_pct']}%"
        )
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        console.print(f"Saved outputs to {out}")


@app.command("bench-generate")
def bench_generate_cmd(
    shots: str = typer.Option("5,50,500,1200", "--shots", help="Comma-separated shot counts."),
    n_test: int = typer.Option(20, "--n-test", help="Number of held-out test records."),
    out: Path = typer.Option(Path("results/generative_json_scaling.json"), "--out", help="Output JSON artifact path."),
) -> None:
    """Run live non-classification Structured JSON Synthesis benchmark vs matched RAG-10."""
    client = SavantClient()
    shots_list = [int(x.strip()) for x in shots.split(",") if x.strip()]
    res = run_generative_json_benchmark(client, shots_list=shots_list, n_test=n_test, out_path=out)
    console.print(f"[bold green]Saved generative JSON benchmark to {out}[/bold green] ({res['wall_time_s']}s)")


@app.command("report")
def report_cmd(
    results_dir: Path = typer.Option(Path("results"), "--results-dir", help="Directory containing ZeroGrad JSON artifacts."),
    out: Path = typer.Option(Path("results/report.html"), "--out", help="Output self-contained HTML dashboard."),
) -> None:
    """Build a self-contained interactive HTML dashboard from saved ZeroGrad benchmark artifacts."""
    output_file = build_html_report(results_dir, out)
    console.print(f"[bold green]Generated interactive HTML dashboard:[/bold green] {output_file}")
