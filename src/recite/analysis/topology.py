"""Graph topology analysis for ReCITE causal graphs."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from recite.dataset import _get_overall_scores
from recite.evaluator import parse_fine_grained_yaml
from recite.helpers import (
    get_default_db_path,
    get_default_judge_model,
    get_default_output_dir,
)


def compute_graph_metrics(graph: nx.DiGraph) -> dict[str, Any] | None:
    """Compute topology metrics for a single directed graph."""
    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()

    if n_nodes == 0:
        return None

    density = nx.density(graph)

    in_degrees = [d for _, d in graph.in_degree()]
    out_degrees = [d for _, d in graph.out_degree()]
    avg_degree = np.mean([d for _, d in graph.degree()]) if n_nodes > 0 else 0

    n_sources = sum(1 for d in in_degrees if d == 0)
    n_sinks = sum(1 for d in out_degrees if d == 0)

    graph_undir = graph.to_undirected()
    avg_clustering = nx.average_clustering(graph_undir)

    n_cycles = 0
    frac_in_cycles = 0.0
    try:
        import igraph as ig

        nodes = list(graph.nodes())
        node_to_idx = {n: i for i, n in enumerate(nodes)}
        edge_set = {(node_to_idx[u], node_to_idx[v]) for u, v in graph.edges()}
        graph_ig = ig.Graph(n=len(nodes), edges=list(edge_set), directed=True)

        cycles = list(graph_ig.simple_cycles())
        n_cycles = len(cycles)
        nodes_in_cycles = {n for c in cycles for n in c}
        frac_in_cycles = len(nodes_in_cycles) / n_nodes if n_nodes > 0 else 0.0
    except Exception:
        n_cycles = 0
        frac_in_cycles = 0.0

    sccs = list(nx.strongly_connected_components(graph))
    n_sccs = len(sccs)
    largest_scc = max(len(c) for c in sccs) if sccs else 0

    wccs = list(nx.weakly_connected_components(graph))
    n_wccs = len(wccs)

    if n_wccs == 1 and n_nodes > 1:
        try:
            avg_path_length = nx.average_shortest_path_length(graph)
        except Exception:
            avg_path_length = np.nan
    else:
        avg_path_length = np.nan

    bc = nx.betweenness_centrality(graph)
    bc_variance = np.var(list(bc.values())) if bc else 0.0

    n_chains = 0
    n_forks = 0
    n_colliders = 0

    for node in graph.nodes():
        successors = list(graph.successors(node))
        predecessors = list(graph.predecessors(node))

        if len(successors) >= 2:
            n_forks += len(successors) * (len(successors) - 1) // 2

        if len(predecessors) >= 2:
            n_colliders += len(predecessors) * (len(predecessors) - 1) // 2

        for pred in predecessors:
            for succ in successors:
                if pred != succ:
                    n_chains += 1

    return {
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "density": density,
        "avg_degree": avg_degree,
        "n_sources": n_sources,
        "n_sinks": n_sinks,
        "avg_clustering": avg_clustering,
        "n_cycles": n_cycles,
        "frac_in_cycles": frac_in_cycles,
        "n_sccs": n_sccs,
        "largest_scc": largest_scc,
        "n_wccs": n_wccs,
        "avg_path_length": avg_path_length,
        "bc_variance": bc_variance,
        "n_chains": n_chains,
        "n_forks": n_forks,
        "n_colliders": n_colliders,
    }


def build_graph_from_edges(edges: list[dict[str, Any]]) -> nx.DiGraph:
    """Build a NetworkX DiGraph from a list of edge dicts."""
    graph = nx.DiGraph()
    for edge in edges:
        src = edge.get("source")
        tgt = edge.get("target") or edge.get("sink")
        if src and tgt:
            graph.add_edge(src, tgt)
    return graph


def load_graphs_from_db(db_path: Path) -> dict[int, list[dict[str, Any]]]:
    """Load graph edges from database, indexed by sample_id."""
    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT sample_id, corrected_json FROM causal_graphs").fetchall()
    conn.close()

    graphs: dict[int, list[dict[str, Any]]] = {}
    for sample_id, edges_json in rows:
        try:
            edges = json.loads(edges_json)
            graphs[sample_id] = edges
        except (json.JSONDecodeError, TypeError):
            continue
    return graphs


def summarize_metric(metrics: list[dict[str, Any]], key: str) -> dict[str, float]:
    """Compute summary statistics for a metric across all graphs."""
    vals = [m[key] for m in metrics if m is not None and not np.isnan(m[key])]
    if not vals:
        return {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan, "median": np.nan}
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "median": float(np.median(vals)),
    }


def print_summary_table(metrics: list[dict[str, Any]]) -> None:
    """Print formatted summary table of all metrics."""
    print(f"\n## Graph Topology Metrics Summary (N = {len(metrics)} graphs)\n")
    print("| Metric | Mean | Std | Min | Median | Max |")
    print("|--------|------|-----|-----|--------|-----|")

    metric_labels = [
        ("n_nodes", "Nodes"),
        ("n_edges", "Edges"),
        ("density", "Density"),
        ("avg_degree", "Avg Degree"),
        ("n_sources", "Sources (in=0)"),
        ("n_sinks", "Sinks (out=0)"),
        ("avg_clustering", "Avg Clustering"),
        ("n_cycles", "Cycles"),
        ("frac_in_cycles", "% Nodes in Cycles"),
        ("n_sccs", "SCCs"),
        ("largest_scc", "Largest SCC"),
        ("avg_path_length", "Avg Path Length"),
        ("bc_variance", "Betweenness Var"),
        ("n_chains", "Chain Motifs"),
        ("n_forks", "Fork Motifs"),
        ("n_colliders", "Collider Motifs"),
    ]

    for key, label in metric_labels:
        stats = summarize_metric(metrics, key)
        print(
            f"| {label} | {stats['mean']:.2f} | {stats['std']:.2f} | {stats['min']:.2f} | "
            f"{stats['median']:.2f} | {stats['max']:.2f} |"
        )


def create_visualizations(metrics: list[dict[str, Any]], output_dir: Path) -> None:
    """Create the topology figures."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for topology figures. Install matplotlib to save plots."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist([m["n_nodes"] for m in metrics], bins=20, color="#3498db", alpha=0.7)
    ax.set_xlabel("Node Count")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Node Counts")
    plt.tight_layout()
    plt.savefig(output_dir / "node_count_dist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist([m["n_edges"] for m in metrics], bins=20, color="#2ecc71", alpha=0.7)
    ax.set_xlabel("Edge Count")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Edge Counts")
    plt.tight_layout()
    plt.savefig(output_dir / "edge_count_dist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist([m["density"] for m in metrics], bins=20, color="#9b59b6", alpha=0.7)
    ax.set_xlabel("Density")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Graph Density")
    plt.tight_layout()
    plt.savefig(output_dir / "density_dist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist([m["n_cycles"] for m in metrics], bins=20, color="#e74c3c", alpha=0.7)
    ax.set_xlabel("Cycle Count")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Cycle Counts")
    plt.tight_layout()
    plt.savefig(output_dir / "cycle_count_dist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist([m["avg_clustering"] for m in metrics], bins=20, color="#f1c40f", alpha=0.7)
    ax.set_xlabel("Clustering Coefficient")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Clustering Coefficients")
    plt.tight_layout()
    plt.savefig(output_dir / "clustering_dist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["Chains", "Forks", "Colliders"]
    means = [np.mean([m["n_chains"] for m in metrics]),
             np.mean([m["n_forks"] for m in metrics]),
             np.mean([m["n_colliders"] for m in metrics])]
    ax.bar(labels, means, color=["#3498db", "#2ecc71", "#e74c3c"], alpha=0.7)
    ax.set_ylabel("Average Count")
    ax.set_title("Average Motif Counts")
    plt.tight_layout()
    plt.savefig(output_dir / "motif_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved 6 figures to {output_dir}/")


def print_additional_insights(metrics: list[dict[str, Any]], graphs_by_sample: dict[int, list[dict[str, Any]]]) -> None:
    """Print additional derived insights."""
    edge_counts = [m["n_edges"] for m in metrics]
    node_counts = [m["n_nodes"] for m in metrics]

    print("\n## Additional Insights\n")
    print(f"Mean nodes per graph: {np.mean(node_counts):.1f}")
    print(f"Mean edges per graph: {np.mean(edge_counts):.1f}")
    print(f"Median edges: {np.median(edge_counts):.1f}")

    ratios = [edge / node if node > 0 else 0 for edge, node in zip(edge_counts, node_counts)]
    print(f"Mean edges/node ratio: {np.mean(ratios):.2f}")

    all_degrees = []
    for edges in graphs_by_sample.values():
        graph = build_graph_from_edges(edges)
        all_degrees.extend([d for _, d in graph.degree()])

    degree_counts = Counter(all_degrees)
    print(f"\nDegree distribution (all {len(all_degrees):,} nodes):")
    print(f"  Mean: {np.mean(all_degrees):.2f}")
    print(f"  Median: {np.median(all_degrees):.1f}")
    print(f"  Max: {max(all_degrees)}")
    print(
        f"  Degree 1: {degree_counts[1]:,} nodes "
        f"({100 * degree_counts[1] / len(all_degrees):.1f}%)"
    )
    print(
        f"  Degree 2: {degree_counts[2]:,} nodes "
        f"({100 * degree_counts[2] / len(all_degrees):.1f}%)"
    )
    print(f"  Degree 3+: {sum(v for k, v in degree_counts.items() if k >= 3):,} nodes")


def compute_topology_f1_correlations(
    metrics_by_sample: dict[int, dict[str, Any]],
    db_path: Path,
    judge_model: str,
    task_type: str,
) -> dict[str, dict[str, float]]:
    """Compute correlations between topology metrics and model F1 scores."""
    try:
        from scipy.stats import pearsonr, spearmanr
    except ImportError as exc:
        raise RuntimeError(
            "scipy is required for correlation analysis. Install scipy to compute correlations."
        ) from exc

    print("\n## Topology-Performance Correlation Analysis\n")

    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        """
        SELECT br.sample_id, br.model, be.evaluation_answer
        FROM benchmark_evaluations be
        JOIN benchmark_responses br ON be.response_id = br.id
        WHERE be.evaluator_type = ? AND br.task_type = ?
        """,
        (f"fine_grained_{judge_model}", task_type),
    ).fetchall()
    conn.close()

    sample_f1_scores: dict[int, list[float]] = {}
    print(f"Processing {len(rows)} evaluation results...")

    for sample_idx, _, answer in rows:
        if sample_idx not in metrics_by_sample:
            continue
        try:
            fg = parse_fine_grained_yaml(answer)
            if fg:
                scores = _get_overall_scores(fg)
                f1 = scores.get("overall_f1", 0)
                sample_f1_scores.setdefault(sample_idx, []).append(f1)
        except Exception:
            continue

    sample_mean_f1 = {
        idx: float(np.mean(scores))
        for idx, scores in sample_f1_scores.items()
        if scores
    }

    print(f"Found F1 scores for {len(sample_mean_f1)} samples")

    valid_samples = sorted(set(metrics_by_sample.keys()) & set(sample_mean_f1.keys()))
    if len(valid_samples) < 10:
        print("Insufficient data for correlation analysis")
        return {}

    metric_keys = [
        "n_nodes",
        "n_edges",
        "density",
        "avg_degree",
        "n_sources",
        "n_sinks",
        "avg_clustering",
        "n_cycles",
        "frac_in_cycles",
        "n_sccs",
        "largest_scc",
        "bc_variance",
        "n_chains",
        "n_forks",
        "n_colliders",
    ]

    metric_labels = {
        "n_nodes": "Nodes",
        "n_edges": "Edges",
        "density": "Density",
        "avg_degree": "Avg Degree",
        "n_sources": "Sources",
        "n_sinks": "Sinks",
        "avg_clustering": "Clustering",
        "n_cycles": "Cycles",
        "frac_in_cycles": "% in Cycles",
        "n_sccs": "SCCs",
        "largest_scc": "Largest SCC",
        "bc_variance": "Betweenness Var",
        "n_chains": "Chains",
        "n_forks": "Forks",
        "n_colliders": "Colliders",
    }

    f1_values = [sample_mean_f1[idx] for idx in valid_samples]

    print("\n| Metric | Pearson r | p-value | Spearman rho | p-value |")
    print("|--------|-----------|---------|------------|---------|")

    correlations: dict[str, dict[str, float]] = {}
    for key in metric_keys:
        metric_values = [metrics_by_sample[idx][key] for idx in valid_samples]

        if np.std(metric_values) == 0:
            continue

        pearson_r, pearson_p = pearsonr(metric_values, f1_values)
        spearman_r, spearman_p = spearmanr(metric_values, f1_values)

        correlations[key] = {
            "pearson_r": float(pearson_r),
            "pearson_p": float(pearson_p),
            "spearman_r": float(spearman_r),
            "spearman_p": float(spearman_p),
        }

        label = metric_labels.get(key, key)
        sig_p = "*" if pearson_p < 0.05 else ""
        sig_s = "*" if spearman_p < 0.05 else ""
        print(
            f"| {label} | {pearson_r:+.3f}{sig_p} | {pearson_p:.4f} | "
            f"{spearman_r:+.3f}{sig_s} | {spearman_p:.4f} |"
        )

    print("\n* indicates p < 0.05")
    return correlations


def run_topology_analysis(
    db_path: str | Path | None = None,
    output_dir: Path | None = None,
    save_figures: bool = True,
    include_correlations: bool = True,
    judge_model: str = get_default_judge_model(),
    task_type: str = "causal_graph_generation",
) -> dict[str, Any]:
    """Run topology analysis and optionally save plots."""
    db_path = Path(db_path or get_default_db_path())

    print("Loading graphs from database...", flush=True)
    graphs_by_sample = load_graphs_from_db(db_path)
    print(f"Analyzing {len(graphs_by_sample)} graphs...", flush=True)

    metrics: list[dict[str, Any]] = []
    metrics_by_sample: dict[int, dict[str, Any]] = {}
    for i, (sample_id, edges) in enumerate(sorted(graphs_by_sample.items())):
        if i % 50 == 0:
            print(f"Processing graph {i}/{len(graphs_by_sample)}...", flush=True)
        graph = build_graph_from_edges(edges)
        m = compute_graph_metrics(graph)
        if m is not None:
            metrics.append(m)
            metrics_by_sample[sample_id] = m

    print(f"\nComputed metrics for {len(metrics)} graphs", flush=True)

    print_summary_table(metrics)

    if save_figures:
        target_dir = output_dir or Path(get_default_output_dir("topology"))
        create_visualizations(metrics, target_dir)

    print_additional_insights(metrics, graphs_by_sample)

    correlations = {}
    if include_correlations:
        if db_path.exists():
            correlations = compute_topology_f1_correlations(
                metrics_by_sample, db_path, judge_model=judge_model, task_type=task_type
            )
        else:
            print(f"\nSkipping correlation analysis: {db_path} not found")

    return {
        "metrics": metrics,
        "metrics_by_sample": metrics_by_sample,
        "correlations": correlations,
    }
