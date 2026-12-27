"""Command-line interface for ReCITE benchmark."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sqlite3
import sys

import yaml
try:
    from yaml import CSafeLoader as _YAMLLoader
except ImportError:
    from yaml import SafeLoader as _YAMLLoader
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .benchmark import (
    run_benchmark_for_sample,
    correct_causal_graph,
)
from .dataset import (
    PAPER_JUDGE_MODEL,
    ReCITEDataset,
    _result_evaluator_type,
    load_dataset as load_recite_dataset,
    get_paper_results,
    export_to_parquet,
    import_hf_to_db,
    load_responses_from_db,
    load_evaluations_from_db,
)
from .evaluator import (
    evaluate_all_responses,
)
from .helpers import (
    create_db,
    get_full_model_metrics,
    format_metrics_table,
    get_default_db_path,
    get_default_correction_model,
    get_default_judge_model,
    get_default_results_source,
    get_default_output_dir,
)
from .openrouter import OpenRouterModelUnavailable
from tabulate import tabulate

DEFAULT_DB_PATH = get_default_db_path()
DEFAULT_RESULTS_SOURCE = get_default_results_source()

DEFAULT_CORRECTION_MODEL = get_default_correction_model()
DEFAULT_JUDGE_MODEL = get_default_judge_model()
_DATASET_INIT_LOCK: asyncio.Lock | None = None
_DATASET_READY: set[str] = set()


def _get_dataset_init_lock() -> asyncio.Lock:
    global _DATASET_INIT_LOCK
    if _DATASET_INIT_LOCK is None:
        _DATASET_INIT_LOCK = asyncio.Lock()
    return _DATASET_INIT_LOCK


async def _ensure_dataset_seeded(db_path: str, dataset: ReCITEDataset) -> None:
    lock = _get_dataset_init_lock()
    async with lock:
        if db_path in _DATASET_READY:
            return

        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM causal_graphs")
        row = cursor.fetchone()
        existing = row[0] if row else 0

        if existing < len(dataset):
            for item in dataset:
                cursor.execute("SELECT 1 FROM causal_graphs WHERE sample_id = ?", (item.id,))
                if cursor.fetchone() is None:
                    cursor.execute(
                        "INSERT INTO causal_graphs (sample_id, domains, corrected_json, input_text) "
                        "VALUES (?, ?, ?, ?)",
                        (item.id, json.dumps(item.domains), json.dumps(item.edges), item.input_text),
                    )
            conn.commit()

        conn.close()
        _DATASET_READY.add(db_path)


async def run_benchmark_async(
    model: str,
    db_path: str = DEFAULT_DB_PATH,
    provide_node_names: bool = False,
    correction_model: str | None = DEFAULT_CORRECTION_MODEL,
    sample_ids: list[int] | None = None,
    max_concurrent: int = 5,
    skip_if_exists: bool = True,
    temperature: float | None = None,
    max_tokens: int = 100000,
    extra_body: dict[str, Any] | None = None,
) -> None:
    """Run the benchmark for a model."""
    dataset = load_recite_dataset()
    create_db(db_path)

    await _ensure_dataset_seeded(db_path, dataset)

    samples: list[dict[str, Any]] = []
    for item in dataset:
        if sample_ids and item.id not in sample_ids:
            continue
        samples.append({
            "id": item.id,
            "input_text": item.input_text,
            "edges": item.edges,
        })

    task_type = (
        "causal_graph_generation_with_node_names"
        if provide_node_names
        else "causal_graph_generation"
    )
    skip_db_check = skip_if_exists
    if skip_if_exists:
        conn = sqlite3.connect(db_path)
        cursor = conn.execute(
            "SELECT sample_id FROM benchmark_responses WHERE model = ? AND task_type = ?",
            (model, task_type),
        )
        existing_ids = {row[0] for row in cursor.fetchall()}
        conn.close()
        if existing_ids:
            samples = [sample for sample in samples if sample["id"] not in existing_ids]
        skip_db_check = False

    if not samples:
        print("No samples to process")
        return
    print(f"Running benchmark for {model}")
    print(f"  Task type: {task_type}")
    print(f"  Samples: {len(samples)}")
    print(f"  DB path: {db_path}")
    print(f"  Correction model: {correction_model or 'None'}")
    print(f"  Missing only: {skip_if_exists}")
    print()

    semaphore = asyncio.Semaphore(max_concurrent)
    model_unavailable = asyncio.Event()
    unavailable_logged = False
    successful = 0
    failed = 0

    async def run_sample(sample: dict[str, Any]) -> bool:
        nonlocal unavailable_logged
        if model_unavailable.is_set():
            return False
        async with semaphore:
            if model_unavailable.is_set():
                return False
            try:
                result = await run_benchmark_for_sample(
                    sample_id=sample["id"],
                    input_text=sample["input_text"],
                    ground_truth_edges=sample["edges"],
                    model=model,
                    provide_node_names=provide_node_names,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    db_path=db_path,
                    correction_model=correction_model,
                    skip_if_exists=skip_db_check,
                    extra_body=extra_body,
                )
            except OpenRouterModelUnavailable as exc:
                if not model_unavailable.is_set():
                    model_unavailable.set()
                if not unavailable_logged:
                    unavailable_logged = True
                    print(f"Skipping remaining samples for {model}: {exc}")
                return False
            return result is not None

    with tqdm(total=len(samples), desc="Processing") as pbar:
        tasks = [run_sample(s) for s in samples]
        for coro in asyncio.as_completed(tasks):
            result = await coro
            if result:
                successful += 1
            else:
                failed += 1
            pbar.update(1)

    print()
    print(f"Completed: {successful} successful, {failed} failed")


async def run_benchmark_models_async(
    models: list[str],
    model_concurrent: int,
    **kwargs: Any,
) -> None:
    """Run benchmarks for multiple models with model-level concurrency."""
    if not models:
        print("No models provided")
        return

    max_models = model_concurrent if model_concurrent > 0 else len(models)
    semaphore = asyncio.Semaphore(max_models)

    async def run_one(model: str) -> None:
        async with semaphore:
            await run_benchmark_async(model=model, **kwargs)

    tasks = [asyncio.create_task(run_one(model)) for model in models]
    for coro in asyncio.as_completed(tasks):
        await coro


def _apply_dataset_filters(
    dataset: ReCITEDataset,
    domain: str | None = None,
    domains: list[str] | None = None,
    domains_all: bool = False,
    source: str | None = None,
    earliest_date: str | None = None,
    latest_date: str | None = None,
) -> ReCITEDataset:
    if domain:
        dataset = dataset.filter_by_domain(domain)
    if domains:
        dataset = dataset.filter_by_domains(domains, require_all=domains_all)
    if source:
        dataset = dataset.filter_by_source(source)
    if earliest_date:
        dataset = dataset.filter_by_date_after(earliest_date)
    if latest_date:
        dataset = dataset.filter_by_date_before(latest_date)
    return dataset


def _resolve_sample_ids(
    sample_ids_arg: str | None,
    domain: str | None = None,
    domains: list[str] | None = None,
    domains_all: bool = False,
    source: str | None = None,
    earliest_date: str | None = None,
    latest_date: str | None = None,
) -> list[int] | None:
    has_filters = any([domain, domains, source, earliest_date, latest_date])
    if not sample_ids_arg and not has_filters:
        return None

    explicit_ids: set[int] | None = None
    if sample_ids_arg:
        explicit_ids = {int(s.strip()) for s in sample_ids_arg.split(",") if s.strip()}

    dataset = load_recite_dataset()
    if has_filters:
        dataset = _apply_dataset_filters(
            dataset,
            domain=domain,
            domains=domains,
            domains_all=domains_all,
            source=source,
            earliest_date=earliest_date,
            latest_date=latest_date,
        )

    ids = set(dataset.get_sample_ids())
    if explicit_ids is not None:
        ids &= explicit_ids

    return sorted(ids)


def run_benchmark(args: argparse.Namespace) -> None:
    """Run benchmark command handler."""
    models: list[str] = []
    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.model:
        if models:
            print("Provide either a single model or --models, not both.")
            return
        models = [args.model]
    if not models:
        print("No model provided. Supply a model or use --models.")
        return

    domain_list = [d.strip() for d in args.domains.split(",")] if args.domains else None
    sample_ids = _resolve_sample_ids(
        args.samples,
        domain=args.domain,
        domains=domain_list,
        domains_all=args.domains_all,
        source=args.source,
        earliest_date=args.earliest_date,
        latest_date=args.latest_date,
    )
    if sample_ids is not None and not sample_ids:
        print("No samples match the specified filters.")
        return

    run_kwargs = dict(
        db_path=args.db,
        provide_node_names=args.with_nodes,
        correction_model=args.correction_model if not args.no_correction else None,
        sample_ids=sample_ids,
        max_concurrent=args.concurrent,
        skip_if_exists=not args.overwrite,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    if len(models) == 1:
        asyncio.run(run_benchmark_async(model=models[0], **run_kwargs))
    else:
        asyncio.run(
            run_benchmark_models_async(
                models=models,
                model_concurrent=max(args.max_model_concurrent, 1),
                **run_kwargs,
            )
        )


def _get_results_from_source(
    source: str,
    evaluator: str,
    task_type: str,
    judge_model: str | None = None,
) -> dict[str, dict] | None:
    """Load results from the specified source (huggingface, .db file, or parquet dir)."""
    source_lower = source.lower()

    if source_lower == "published":
        return get_paper_results(evaluator, task_type, repo="published", judge_model=judge_model)
    if source_lower in ("huggingface", "hf"):
        return get_paper_results(evaluator=evaluator, task_type=task_type, judge_model=judge_model)

    target = _result_evaluator_type(evaluator, judge_model)
    source_path = Path(source)

    # SQLite database
    if source_path.suffix == ".db" or (source_path.exists() and source_path.is_file()):
        if evaluator == "deterministic":
            metrics = get_full_model_metrics(str(source_path), task_type)
            # Keep the legacy SQLite key for existing JSON consumers.
            return {model: {**row, "n": row["sample_count"]} for model, row in metrics.items()}
        else:
            # Query directly with SQL filters for efficiency
            from .dataset import _compute_fine_grained_metrics
            import numpy as np
            import sqlite3

            conn = sqlite3.connect(str(source_path))
            cursor = conn.cursor()

            cursor.execute("""
                SELECT r.model, e.score, e.evaluation_answer
                FROM benchmark_evaluations e
                JOIN benchmark_responses r ON e.response_id = r.id
                WHERE r.task_type = ? AND e.evaluator_type = ?
            """, (task_type, target))

            model_scores: dict[str, list[dict]] = {}
            for model, score, answer in cursor.fetchall():
                if model not in model_scores:
                    model_scores[model] = []

                if evaluator == "fine_grained":
                    if not answer:
                        continue
                    try:
                        match = re.search(r'```yaml\s*(.*?)\s*```', answer, re.DOTALL)
                        if match:
                            fg = yaml.load(match.group(1), Loader=_YAMLLoader)
                        else:
                            fg = yaml.load(answer, Loader=_YAMLLoader)
                        if fg:
                            model_scores[model].append({"fine_grained": fg, "score": score})
                    except:
                        pass
                else:
                    model_scores[model].append({"score": score})

            conn.close()

            results = {}
            for model, scores_list in model_scores.items():
                if not scores_list:
                    continue

                if evaluator == "fine_grained":
                    results[model] = _compute_fine_grained_metrics(scores_list)
                else:
                    scores = [s["score"] for s in scores_list]
                    results[model] = {
                        "score": {"mean": np.mean(scores), "std": np.std(scores)},
                        "n": len(scores_list),
                    }

            return results

    # Parquet directory
    if source_path.is_dir():
        responses_path = source_path / "responses.parquet"
        evaluations_path = source_path / "evaluations.parquet"

        if not responses_path.exists() and not evaluations_path.exists():
            print(f"No parquet files found in {source_path}")
            return None

        import numpy as np
        import pandas as pd

        from .dataset import _compute_fine_grained_metrics

        if evaluator == "deterministic" and responses_path.exists():
            # Compute deterministic metrics from responses
            from .helpers import calculate_full_metrics, nodes_to_node_dict, prediction_edges

            df = pd.read_parquet(responses_path)
            dataset = load_recite_dataset()
            sample_lookup = {s.id: s for s in dataset}

            filtered = df[df["task_type"] == task_type]
            model_metrics: dict[str, dict[str, list[float]]] = {}

            for _, row in filtered.iterrows():
                sample_id = row["sample_id"]
                if sample_id not in sample_lookup:
                    continue

                sample = sample_lookup[sample_id]
                gt_edges = sample.edges
                gen_edges = prediction_edges(row["corrected_answer"] or row["response_answer"])
                if gen_edges is None:
                    continue

                try:
                    if task_type == "causal_graph_generation_with_node_names":
                        all_nodes: set[str] = set()
                        for edge in gt_edges:
                            all_nodes.add(edge["source"])
                            all_nodes.add(edge.get("sink") or edge.get("target"))

                        node_dict = nodes_to_node_dict(all_nodes)
                        id_to_name = {n["id"]: n["name"] for n in node_dict["nodes"]}

                        converted_edges = []
                        for rel in gen_edges:
                            src = rel.get("source")
                            snk = rel.get("sink") or rel.get("target")
                            if isinstance(src, int):
                                src = id_to_name.get(src, str(src))
                            if isinstance(snk, int):
                                snk = id_to_name.get(snk, str(snk))
                            converted_edges.append({"source": src, "sink": snk})
                        gen_edges = converted_edges

                    metrics = calculate_full_metrics(gt_edges, gen_edges)
                    model = row["model"]

                    if model not in model_metrics:
                        model_metrics[model] = {k: [] for k in metrics.keys()}

                    for k, v in metrics.items():
                        model_metrics[model][k].append(v)

                except (json.JSONDecodeError, KeyError, TypeError):
                    continue

            def stats(vals: list) -> dict:
                return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

            results = {}
            for model, m in model_metrics.items():
                results[model] = {
                    "node_precision": stats(m["node_precision"]),
                    "node_recall": stats(m["node_recall"]),
                    "edge_precision": stats(m["edge_precision"]),
                    "edge_recall": stats(m["edge_recall"]),
                    "f1": stats(m["f1"]),
                    "shd": stats(m["shd"]),
                    "normalized_shd": stats(m["normalized_shd"]),
                    "n": len(m["f1"]),
                }
            return results

        elif evaluations_path.exists():
            df = pd.read_parquet(evaluations_path)
            df = df[(df["task_type"] == task_type) & (df["evaluator_type"] == target)]

            model_scores: dict[str, list[dict]] = {}
            for _, row in df.iterrows():
                model = row["model"]
                if model not in model_scores:
                    model_scores[model] = []

                if evaluator == "fine_grained":
                    try:
                        answer = row["evaluation_answer"]
                        match = re.search(r'```yaml\s*(.*?)\s*```', answer, re.DOTALL)
                        if match:
                            fg = yaml.safe_load(match.group(1))
                        else:
                            fg = yaml.safe_load(answer)
                        if fg:
                            model_scores[model].append({"fine_grained": fg, "score": row["score"]})
                    except:
                        pass
                else:
                    model_scores[model].append({"score": row["score"]})

            results = {}
            for model, scores_list in model_scores.items():
                if not scores_list:
                    continue

                if evaluator == "fine_grained":
                    results[model] = _compute_fine_grained_metrics(scores_list)
                else:
                    scores = [s["score"] for s in scores_list]
                    results[model] = {
                        "score": {"mean": np.mean(scores), "std": np.std(scores)},
                        "n": len(scores_list),
                    }

            return results

    print(f"Unknown source: {source}")
    return None


def show_results(args: argparse.Namespace) -> None:
    """Show results from any source (HuggingFace, SQLite, or parquet)."""
    if args.fine_grained:
        evaluator = "fine_grained"
    elif args.deterministic:
        evaluator = "deterministic"
    else:
        evaluator = "deterministic" if args.with_nodes else "fine_grained"

    task_type = (
        "causal_graph_generation_with_node_names"
        if args.with_nodes
        else "causal_graph_generation"
    )

    source = args.source
    source_display = "HuggingFace" if source.lower() in ("huggingface", "hf") else source
    print(f"Loading results from {source_display}...")

    judge_model = getattr(args, 'judge_model', None)
    results = _get_results_from_source(source, evaluator, task_type, judge_model)

    if not results:
        print("No results found")
        return

    if evaluator == "fine_grained":
        print(f"\nReCITE Results - Fine-Grained LLM Evaluation ({judge_model or PAPER_JUDGE_MODEL})")
        print("Metrics computed from per-node/per-edge labels. SHD = FP + FN edges, Norm SHD = SHD / n(n-1)\n")

        headers = ["Model", "Node Prec", "Node Rec", "Edge Prec", "Edge Rec", "F1", "SHD", "Norm SHD", "N"]
        rows = []
        for model, data in sorted(
            results.items(), key=lambda x: x[1]["f1"]["mean"], reverse=True
        ):
            rows.append([
                model,
                f"{data['node_precision']['mean']:.3f}±{data['node_precision']['std']:.3f}",
                f"{data['node_recall']['mean']:.3f}±{data['node_recall']['std']:.3f}",
                f"{data['edge_precision']['mean']:.3f}±{data['edge_precision']['std']:.3f}",
                f"{data['edge_recall']['mean']:.3f}±{data['edge_recall']['std']:.3f}",
                f"{data['f1']['mean']:.3f}±{data['f1']['std']:.3f}",
                f"{data['shd']['mean']:.1f}±{data['shd']['std']:.1f}",
                f"{data['normalized_shd']['mean']:.3f}±{data['normalized_shd']['std']:.3f}",
                data["n"],
            ])
    elif evaluator == "deterministic":
        if source.lower() == "published":
            print("\nReCITE Results - Table 4 (node names given)\n")
        else:
            print("\nReCITE Results - Deterministic Metrics")
            print("Precision/Recall/F1 computed using CDT metrics, SHD = Structural Hamming Distance\n")

        def display(metric: dict, digits: int = 3) -> str:
            mean, std = metric["mean"], metric["std"]
            value = f"{mean:.{digits}f}"
            return value if std is None else f"{value}±{std:.{digits}f}"

        headers = ["Model", "Precision", "Recall", "F1", "SHD", "N"]
        rows = []
        for model, data in sorted(
            results.items(), key=lambda x: x[1]["f1"]["mean"], reverse=True
        ):
            rows.append([
                model,
                display(data["edge_precision"]),
                display(data["edge_recall"]),
                display(data["f1"]),
                display(data["shd"], 1),
                data["n"],
            ])
    else:
        print(f"\nReCITE Results - Graph Similarity")
        print("Score is normalized SHD similarity\n")

        headers = ["Model", "Graph Similarity", "N"]
        rows = []
        for model, data in sorted(
            results.items(), key=lambda x: x[1]["score"]["mean"], reverse=True
        ):
            rows.append([
                model,
                f"{data['score']['mean']:.3f}±{data['score']['std']:.3f}",
                data["n"],
            ])

    print(tabulate(
        rows, headers=headers, tablefmt=args.format, disable_numparse=source.lower() == "published"
    ))


def export_results(args: argparse.Namespace) -> None:
    """Export results to JSON."""
    if args.fine_grained:
        evaluator = "fine_grained"
    elif args.deterministic:
        evaluator = "deterministic"
    else:
        evaluator = "deterministic" if args.with_nodes else "fine_grained"

    task_type = (
        "causal_graph_generation_with_node_names"
        if args.with_nodes
        else "causal_graph_generation"
    )

    results = _get_results_from_source(args.source, evaluator, task_type, args.judge_model)

    if not results:
        print("No results found")
        return

    output = json.dumps(results, indent=2)
    if args.output:
        Path(args.output).write_text(output)
        print(f"Results exported to {args.output}")
    else:
        print(output)


def export_db_to_parquet(args: argparse.Namespace) -> None:
    """Export local database to parquet files."""
    output_dir = Path(args.output) if args.output else Path(".")

    print(f"Exporting {args.db} to parquet...")
    paths = export_to_parquet(
        db_path=args.db,
        output_dir=output_dir,
        include_responses=not args.evaluations_only,
        include_evaluations=not args.responses_only,
    )

    for name, path in paths.items():
        print(f"  {name}: {path}")
    print("Done!")


def import_hf_to_db_command(args: argparse.Namespace) -> None:
    """Import HuggingFace parquet data into a local SQLite DB."""
    print(f"Importing HuggingFace dataset into {args.db}...")
    summary = import_hf_to_db(
        db_path=args.db,
        repo=args.repo,
        include_responses=not args.skip_responses,
        include_evaluations=not args.skip_evaluations,
        include_graphs=not args.skip_graphs,
    )

    print("Import summary:")
    print(f"  Graphs inserted: {summary['graphs_inserted']}")
    print(f"  Responses inserted: {summary['responses_inserted']}")
    print(f"  Responses skipped: {summary['responses_skipped']}")
    print(f"  Evaluations inserted: {summary['evaluations_inserted']}")
    print(f"  Evaluations skipped: {summary['evaluations_skipped']}")
    print(f"  Evaluations missing: {summary['evaluations_missing']}")


def _handle_analysis_error(exc: Exception, label: str) -> None:
    print(f"{label} analysis failed: {exc}")


def analyze_explicitness(args: argparse.Namespace) -> None:
    try:
        from recite.analysis.explicitness import run_explicitness_analysis
        output_dir = Path(args.out_dir) if args.out_dir else None
        run_explicitness_analysis(output_dir=output_dir, save_figures=not args.no_figures)
    except Exception as exc:
        _handle_analysis_error(exc, "Explicitness")


def analyze_topology(args: argparse.Namespace) -> None:
    try:
        from recite.analysis.topology import run_topology_analysis
        run_topology_analysis(
            db_path=args.db,
            output_dir=Path(args.out_dir) if args.out_dir else None,
            save_figures=not args.no_figures,
            include_correlations=not args.no_correlations,
            judge_model=args.judge_model,
            task_type=args.task_type,
        )
    except Exception as exc:
        _handle_analysis_error(exc, "Topology")


def analyze_diversity(args: argparse.Namespace) -> None:
    try:
        from recite.analysis.diversity import run_diversity_analysis
        run_diversity_analysis(
            db_path=args.db,
            output_dir=args.out_dir,
            openalex_email=args.openalex_email,
            openalex_delay=args.openalex_delay,
        )
    except Exception as exc:
        _handle_analysis_error(exc, "Diversity")


def analyze_cluster_performance(args: argparse.Namespace) -> None:
    try:
        from recite.analysis.cluster_performance import run_cluster_performance_analysis
        run_cluster_performance_analysis(
            db_path=args.db,
            output_dir=args.out_dir,
            judge_model=args.judge_model,
            task_type=args.task_type,
        )
    except Exception as exc:
        _handle_analysis_error(exc, "Cluster performance")


def analyze_fine_grained_dist(args: argparse.Namespace) -> None:
    try:
        from recite.analysis.fine_grained_scores import run_fine_grained_score_distribution
        run_fine_grained_score_distribution(
            db_path=args.db,
            judge_model=args.judge_model,
            task_type=args.task_type,
        )
    except Exception as exc:
        _handle_analysis_error(exc, "Fine-grained distribution")


def analyze_paper_artifacts(args: argparse.Namespace) -> None:
    try:
        from recite.analysis.paper_artifacts import run_paper_artifacts
        run_paper_artifacts(
            db_path=args.db,
            out_dir=args.out_dir,
            judge_model=args.judge_model,
            task_type=args.task_type,
        )
    except Exception as exc:
        _handle_analysis_error(exc, "Paper artifacts")


def analyze_costs(args: argparse.Namespace) -> None:
    try:
        from recite.analysis.costs import run_cost_estimate
        run_cost_estimate(
            per_bucket=args.per_bucket,
            buckets=args.buckets,
            max_concurrent=args.max_concurrent,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            include_judge=not args.no_judge,
        )
    except Exception as exc:
        _handle_analysis_error(exc, "Cost estimate")


def analyze_normalization_ablation(args: argparse.Namespace) -> None:
    try:
        from recite.analysis.normalization_ablation import run_normalization_ablation
        run_normalization_ablation(
            db_path=args.db,
            output_dir=args.out_dir,
            n=args.n,
            run_all=args.all,
            seed=args.seed,
            samples=args.samples,
            plos_only=args.plos_only,
            concurrent=args.concurrent,
            timeout=args.timeout,
            task_name=args.task_name,
            fetch_only=args.fetch_only,
            model=args.model,
        )
    except Exception as exc:
        _handle_analysis_error(exc, "Normalization ablation")


async def run_evaluate_async(
    model: str,
    db_path: str = DEFAULT_DB_PATH,
    task_type: str = "causal_graph_generation",
    max_concurrent: int = 5,
    skip_if_exists: bool = True,
    sample_ids: list[int] | None = None,
    include_models: list[str] | None = None,
    exclude_models: list[str] | None = None,
    extra_body: dict[str, Any] | None = None,
) -> None:
    """Run fine-grained LLM-as-judge evaluations on benchmark responses."""
    print("Running fine-grained LLM evaluation")
    print(f"  Evaluator model: {model}")
    print(f"  Task type: {task_type}")
    print(f"  DB path: {db_path}")
    print(f"  Max concurrent: {max_concurrent}")
    print(f"  Missing only: {skip_if_exists}")
    if include_models:
        print(f"  Include models: {', '.join(include_models)}")
    if exclude_models:
        print(f"  Exclude models: {', '.join(exclude_models)}")
    if sample_ids is not None:
        print(f"  Sample filter: {len(sample_ids)} samples")
    print()

    evaluated_ids = await evaluate_all_responses(
        model=model,
        task_type=task_type,
        db_path=db_path,
        max_concurrent=max_concurrent,
        skip_if_exists=skip_if_exists,
        sample_ids=sample_ids,
        include_models=include_models,
        exclude_models=exclude_models,
        extra_body=extra_body,
    )

    print(f"\nEvaluated {len(evaluated_ids)} responses")
    if evaluated_ids:
        print(f"Response IDs: {evaluated_ids[:10]}{'...' if len(evaluated_ids) > 10 else ''}")


def run_evaluate(args: argparse.Namespace) -> None:
    """Run LLM-as-judge evaluation command handler."""
    task_type = (
        "causal_graph_generation_with_node_names"
        if args.with_nodes
        else "causal_graph_generation"
    )
    domain_list = [d.strip() for d in args.domains.split(",")] if args.domains else None
    sample_ids = _resolve_sample_ids(
        args.samples,
        domain=args.domain,
        domains=domain_list,
        domains_all=args.domains_all,
        source=args.source,
        earliest_date=args.earliest_date,
        latest_date=args.latest_date,
    )
    if sample_ids is not None and not sample_ids:
        print("No samples match the specified filters.")
        return
    include_models = [m.strip() for m in args.include_models.split(",")] if args.include_models else None
    exclude_models = [m.strip() for m in args.exclude_models.split(",")] if args.exclude_models else None

    asyncio.run(
        run_evaluate_async(
            model=args.model,
            db_path=args.db,
            task_type=task_type,
            max_concurrent=args.concurrent,
            skip_if_exists=not args.overwrite,
            sample_ids=sample_ids,
            include_models=include_models,
            exclude_models=exclude_models,
        )
    )


def show_stats(args: argparse.Namespace) -> None:
    """Show dataset statistics."""
    dataset = load_recite_dataset()

    # Apply filters
    filters_applied = []
    if args.domain:
        dataset = dataset.filter_by_domain(args.domain)
        filters_applied.append(f"domain={args.domain}")
    if args.source:
        dataset = dataset.filter_by_source(args.source)
        filters_applied.append(f"source={args.source}")
    if args.earliest_date:
        dataset = dataset.filter_by_date_after(args.earliest_date)
        filters_applied.append(f"earliest-date={args.earliest_date}")
    if args.latest_date:
        dataset = dataset.filter_by_date_before(args.latest_date)
        filters_applied.append(f"latest-date={args.latest_date}")

    if len(dataset) == 0:
        print("\nNo samples match the specified filters.")
        return

    stats = dataset.statistics()

    # Header
    title = f"ReCITE Dataset Statistics ({stats['total_samples']} samples)"
    if filters_applied:
        title += f" [filtered: {', '.join(filters_applied)}]"
    print(f"\n{title}\n")

    # Summary table
    dr = stats["date_range"]
    date_info = f"{dr['earliest']} to {dr['latest']}"
    if dr.get("samples_with_dates", 0) < stats["total_samples"]:
        date_info += f" ({dr['samples_with_dates']}/{stats['total_samples']} have dates)"

    summary_rows = [
        ["Date Range", date_info],
        ["Nodes", f"{stats['nodes']['min']}-{stats['nodes']['max']} (mean: {stats['nodes']['mean']})"],
        ["Edges", f"{stats['edges']['min']}-{stats['edges']['max']} (mean: {stats['edges']['mean']})"],
        ["Explicitness", f"{stats['explicitness']['min']}-{stats['explicitness']['max']} (mean: {stats['explicitness']['mean']})"],
    ]
    print(tabulate(summary_rows, tablefmt="rounded_outline"))

    if not args.brief:
        # Publication years table
        print(f"\nPublication Years:")
        year_rows = [[year, count] for year, count in stats["publication_years"].items()]
        print(tabulate(year_rows, headers=["Year", "Count"], tablefmt="rounded_outline"))

        # Domains table
        print(f"\nDomains ({len(stats['domains'])} total):")
        domain_rows = [
            [domain, count, f"{count / stats['total_samples'] * 100:.1f}%"]
            for domain, count in list(stats["domains"].items())[:15]
        ]
        print(tabulate(domain_rows, headers=["Domain", "Count", "%"], tablefmt="rounded_outline"))
        if len(stats["domains"]) > 15:
            print(f"  ... and {len(stats['domains']) - 15} more")

        # Sources table
        print(f"\nSources/Journals ({len(stats['sources'])} total):")
        source_rows = [
            [source, count, f"{count / stats['total_samples'] * 100:.1f}%"]
            for source, count in list(stats["sources"].items())[:10]
        ]
        print(tabulate(source_rows, headers=["Source", "Count", "%"], tablefmt="rounded_outline"))
        if len(stats["sources"]) > 10:
            print(f"  ... and {len(stats['sources']) - 10} more")

    if args.json:
        print(f"\nJSON Output:")
        print(json.dumps(stats, indent=2))


def main() -> None:
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(
        prog="recite",
        description="ReCITE: Benchmark for LLM causal reasoning on real-world academic text",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Run benchmark command
    run_parser = subparsers.add_parser("run", help="Run benchmark for a model")
    run_parser.add_argument("model", nargs="?", help="Model identifier (e.g., deepseek/deepseek-r1)")
    run_parser.add_argument(
        "--models",
        help="Comma-separated model identifiers to run concurrently",
    )
    run_parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Database path")
    run_parser.add_argument("--with-nodes", action="store_true", help="Provide node names")
    run_parser.add_argument("--samples", help="Comma-separated sample IDs to process")
    run_parser.add_argument("--domain", help="Filter samples by a single domain")
    run_parser.add_argument("--domains", help="Comma-separated domains (any match by default)")
    run_parser.add_argument("--domains-all", action="store_true", help="Require all domains in --domains")
    run_parser.add_argument("--source", help="Filter samples by source (e.g., PLOS)")
    run_parser.add_argument("--earliest-date", help="Filter samples published on/after date (YYYY-MM-DD)")
    run_parser.add_argument("--latest-date", help="Filter samples published before date (YYYY-MM-DD)")
    run_parser.add_argument("--concurrent", type=int, default=5, help="Max concurrent requests per model")
    run_parser.add_argument(
        "--max-model-concurrent",
        type=int,
        default=1,
        help="Max concurrent models (set >1 to run in parallel)",
    )
    run_parser.add_argument("--overwrite", action="store_true", help="Overwrite existing responses")
    run_parser.add_argument("--no-correction", action="store_true", help="Disable auto-correction")
    run_parser.add_argument(
        "--correction-model",
        default=DEFAULT_CORRECTION_MODEL,
        help="Model for correcting malformed responses",
    )
    run_parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (omit to use provider default)",
    )
    run_parser.add_argument("--max-tokens", type=int, default=100000, help="Max tokens to generate")
    run_parser.set_defaults(func=run_benchmark)

    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Run fine-grained LLM-as-judge evaluation on responses")
    eval_parser.add_argument(
        "model",
        nargs="?",
        default=DEFAULT_JUDGE_MODEL,
        help=f"Evaluator model (default: {DEFAULT_JUDGE_MODEL})",
    )
    eval_parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Database path")
    eval_parser.add_argument("--samples", help="Comma-separated sample IDs to evaluate")
    eval_parser.add_argument("--domain", help="Filter samples by a single domain")
    eval_parser.add_argument("--domains", help="Comma-separated domains (any match by default)")
    eval_parser.add_argument("--domains-all", action="store_true", help="Require all domains in --domains")
    eval_parser.add_argument("--source", help="Filter samples by source (e.g., PLOS)")
    eval_parser.add_argument("--earliest-date", help="Filter samples published on/after date (YYYY-MM-DD)")
    eval_parser.add_argument("--latest-date", help="Filter samples published before date (YYYY-MM-DD)")
    eval_parser.add_argument(
        "--include-models",
        help="Comma-separated generation models to include (filters by response model)",
    )
    eval_parser.add_argument(
        "--exclude-models",
        help="Comma-separated generation models to exclude (filters by response model)",
    )
    eval_parser.add_argument("--with-nodes", action="store_true", help="Evaluate name-assisted mode responses")
    eval_parser.add_argument("--concurrent", type=int, default=5, help="Max concurrent evaluations")
    eval_parser.add_argument("--overwrite", action="store_true", help="Re-evaluate existing responses")
    eval_parser.set_defaults(func=run_evaluate)

    # Stats command
    stats_parser = subparsers.add_parser("stats", help="Show dataset statistics")
    stats_parser.add_argument("--domain", help="Filter by domain (e.g., 'Medicine')")
    stats_parser.add_argument("--source", help="Filter by journal source")
    stats_parser.add_argument("--earliest-date", help="Filter to samples published on/after date (YYYY-MM-DD)")
    stats_parser.add_argument("--latest-date", help="Filter to samples published before date (YYYY-MM-DD)")
    stats_parser.add_argument("--brief", action="store_true", help="Show only summary stats")
    stats_parser.add_argument("--json", action="store_true", help="Include JSON output")
    stats_parser.set_defaults(func=show_stats)

    # Results command (unified)
    results_parser = subparsers.add_parser("results", help="Show benchmark results")
    results_parser.add_argument(
        "--source", "-s",
        default=DEFAULT_RESULTS_SOURCE,
        help="Data source: 'published' (Tables 3 and 4), 'hf', SQLite file or Parquet directory",
    )
    results_parser.add_argument("--with-nodes", action="store_true", help="Show name-assisted mode results")
    eval_group = results_parser.add_mutually_exclusive_group()
    eval_group.add_argument(
        "--deterministic",
        action="store_true",
        help="Show deterministic metrics (Precision/Recall/F1/SHD)",
    )
    eval_group.add_argument(
        "--fine-grained",
        action="store_true",
        help="Show fine-grained LLM evaluation (per-node/per-edge metrics)",
    )
    results_parser.add_argument(
        "--format",
        default="rounded_outline",
        choices=["plain", "simple", "github", "grid", "fancy_grid", "pipe", "rounded_outline"],
        help="Table format",
    )
    results_parser.set_defaults(func=show_results)

    # Export command
    export_parser = subparsers.add_parser("export", help="Export results to JSON")
    export_parser.add_argument(
        "--source", "-s",
        default=DEFAULT_RESULTS_SOURCE,
        help="Data source: 'published' (Tables 3 and 4), 'hf', SQLite file or Parquet directory",
    )
    export_parser.add_argument("--output", "-o", help="Output file path")
    export_parser.add_argument("--with-nodes", action="store_true", help="Filter by with-nodes mode")
    export_eval_group = export_parser.add_mutually_exclusive_group()
    export_eval_group.add_argument("--deterministic", action="store_true", help="Export deterministic metrics")
    export_eval_group.add_argument("--fine-grained", action="store_true", help="Export fine-grained metrics")
    for command in (results_parser, export_parser):
        command.add_argument(
            "--judge-model",
            help=f"Select one fine-grained judge by model ID (default: {PAPER_JUDGE_MODEL})",
        )
    export_parser.set_defaults(func=export_results)

    # Export DB to parquet command
    export_db_parser = subparsers.add_parser(
        "export-db",
        help="Export local database to parquet files (HuggingFace format)",
    )
    export_db_parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Database path")
    export_db_parser.add_argument("--output", "-o", help="Output directory (default: current)")
    export_db_parser.add_argument(
        "--responses-only",
        action="store_true",
        help="Only export responses",
    )
    export_db_parser.add_argument(
        "--evaluations-only",
        action="store_true",
        help="Only export evaluations",
    )
    export_db_parser.set_defaults(func=export_db_to_parquet)

    # Import HF parquet data into DB
    import_hf_parser = subparsers.add_parser(
        "import-hf",
        help="Download HuggingFace parquet files and import them into a local DB",
    )
    import_hf_parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Database path")
    import_hf_parser.add_argument(
        "--repo",
        default="RyanSaklad/ReCITE",
        help="HuggingFace dataset repo ID",
    )
    import_hf_parser.add_argument("--skip-graphs", action="store_true", help="Skip importing causal graphs")
    import_hf_parser.add_argument("--skip-responses", action="store_true", help="Skip importing responses")
    import_hf_parser.add_argument("--skip-evaluations", action="store_true", help="Skip importing evaluations")
    import_hf_parser.set_defaults(func=import_hf_to_db_command)

    # Analyze command group
    analyze_parser = subparsers.add_parser("analyze", help="Run analysis and report artifact workflows")
    analyze_subparsers = analyze_parser.add_subparsers(dest="analysis_command", help="Analysis commands")

    # Explicitness
    explicit_parser = analyze_subparsers.add_parser("explicitness", help="Analyze node explicitness")
    explicit_parser.add_argument(
        "--out-dir",
        default=get_default_output_dir("explicitness"),
        help="Output directory for figures",
    )
    explicit_parser.add_argument("--no-figures", action="store_true", help="Skip saving figures")
    explicit_parser.set_defaults(func=analyze_explicitness)

    # Topology
    topology_parser = analyze_subparsers.add_parser("topology", help="Analyze graph topology metrics")
    topology_parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Database path")
    topology_parser.add_argument(
        "--out-dir",
        default=get_default_output_dir("topology"),
        help="Output directory for figures",
    )
    topology_parser.add_argument("--no-figures", action="store_true", help="Skip saving figures")
    topology_parser.add_argument("--no-correlations", action="store_true", help="Skip correlation analysis")
    topology_parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help=f"Judge model for F1 correlations (default: {DEFAULT_JUDGE_MODEL})",
    )
    topology_parser.add_argument("--task-type", default="causal_graph_generation", help="Task type to analyze")
    topology_parser.set_defaults(func=analyze_topology)

    # Diversity
    diversity_parser = analyze_subparsers.add_parser("diversity", help="Analyze dataset diversity (OpenAlex + embeddings)")
    diversity_parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Database path")
    diversity_parser.add_argument(
        "--out-dir",
        default=get_default_output_dir("diversity"),
        help="Output directory",
    )
    diversity_parser.add_argument("--openalex-email", default="recite-benchmark@example.com", help="Email for OpenAlex polite pool")
    diversity_parser.add_argument("--openalex-delay", type=float, default=0.1, help="Delay between OpenAlex requests")
    diversity_parser.set_defaults(func=analyze_diversity)

    # Cluster performance
    cluster_parser = analyze_subparsers.add_parser("cluster-performance", help="Analyze performance by embedding clusters")
    cluster_parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Database path")
    cluster_parser.add_argument(
        "--out-dir",
        default=get_default_output_dir("diversity"),
        help="Output directory",
    )
    cluster_parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help=f"Fine-grained judge model (default: {DEFAULT_JUDGE_MODEL})",
    )
    cluster_parser.add_argument("--task-type", default="causal_graph_generation", help="Task type to analyze")
    cluster_parser.set_defaults(func=analyze_cluster_performance)

    # Fine-grained distribution
    fg_parser = analyze_subparsers.add_parser("fine-grained-dist", help="Fine-grained label distribution by model")
    fg_parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Database path")
    fg_parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help=f"Fine-grained judge model (default: {DEFAULT_JUDGE_MODEL})",
    )
    fg_parser.add_argument("--task-type", default="causal_graph_generation", help="Task type to analyze")
    fg_parser.set_defaults(func=analyze_fine_grained_dist)

    # Paper artifacts
    artifacts_parser = analyze_subparsers.add_parser("paper-artifacts", help="Generate report tables/figures")
    artifacts_parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Database path")
    artifacts_parser.add_argument(
        "--out-dir",
        default=get_default_output_dir("paper_artifacts"),
        help="Output directory",
    )
    artifacts_parser.add_argument(
        "--judge-model",
        default=PAPER_JUDGE_MODEL,
        help=f"Fine-grained judge model (default: {PAPER_JUDGE_MODEL})",
    )
    artifacts_parser.add_argument("--task-type", default="causal_graph_generation", help="Task type to analyze")
    artifacts_parser.set_defaults(func=analyze_paper_artifacts)

    # Cost estimation
    costs_parser = analyze_subparsers.add_parser("costs", help="Estimate token usage/costs on a small subset")
    costs_parser.add_argument("--per-bucket", type=int, default=4, help="Samples per bucket")
    costs_parser.add_argument("--buckets", type=int, default=3, help="Number of buckets")
    costs_parser.add_argument("--max-concurrent", type=int, default=3, help="Max concurrent requests")
    costs_parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (omit to use provider default)",
    )
    costs_parser.add_argument("--max-tokens", type=int, default=100000, help="Max tokens to generate")
    costs_parser.add_argument("--no-judge", action="store_true", help="Skip judge cost estimates")
    costs_parser.set_defaults(func=analyze_costs)

    # Normalization ablation
    ablation_parser = analyze_subparsers.add_parser("normalization-ablation", help="Run normalization ablation study")
    ablation_parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Database path")
    ablation_parser.add_argument(
        "--out-dir",
        default=get_default_output_dir("normalization_ablation"),
        help="Output directory",
    )
    ablation_parser.add_argument("-n", type=int, default=10, help="Number of samples (ignored if --all)")
    ablation_parser.add_argument("--all", action="store_true", help="Run on ALL samples")
    ablation_parser.add_argument("--seed", type=int, default=42, help="Random seed")
    ablation_parser.add_argument("--samples", type=str, help="Comma-separated sample IDs")
    ablation_parser.add_argument("--plos-only", action="store_true", help="Only use PLOS papers")
    ablation_parser.add_argument("--concurrent", type=int, default=5, help="Max concurrent API calls")
    ablation_parser.add_argument("--timeout", type=int, default=300, help="Timeout per API call in seconds")
    ablation_parser.add_argument("--task-name", type=str, default="normalization_ablation_full", help="Cache name")
    ablation_parser.add_argument("--fetch-only", action="store_true", help="Only fetch and cache papers")
    ablation_parser.add_argument("--model", type=str, default="meta-llama/llama-3.1-8b-instruct", help="Model to use")
    ablation_parser.set_defaults(func=analyze_normalization_ablation)

    args = parser.parse_args()
    if args.verbose:
        os.environ["RECITE_VERBOSE"] = "1"

    if args.command is None:
        parser.print_help()
        sys.exit(1)
    if args.command == "analyze" and getattr(args, "analysis_command", None) is None:
        analyze_parser.print_help()
        sys.exit(1)

    if args.command in ("results", "export") and args.judge_model is not None:
        if args.deterministic or (args.with_nodes and not args.fine_grained):
            parser.error("--judge-model applies only to fine-grained results")
        args.judge_model = args.judge_model.strip()
        if not args.judge_model:
            parser.error("--judge-model requires a model ID")

    if args.command in ("results", "export") and args.source.lower() == "published":
        if (args.with_nodes and args.fine_grained) or (not args.with_nodes and args.deterministic):
            parser.error("Use --source published for Table 3 or add --with-nodes for Table 4")
        if args.judge_model and args.judge_model != PAPER_JUDGE_MODEL:
            parser.error(f"Published results contain only {PAPER_JUDGE_MODEL} judgments")

    args.func(args)


if __name__ == "__main__":
    main()
