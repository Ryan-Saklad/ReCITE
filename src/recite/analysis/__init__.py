"""Analysis utilities and artifact generators for ReCITE."""

from __future__ import annotations

from typing import Any

__all__ = [
    "run_explicitness_analysis",
    "run_topology_analysis",
    "run_fine_grained_score_distribution",
    "run_paper_artifacts",
    "run_diversity_analysis",
    "run_cluster_performance_analysis",
    "run_cost_estimate",
    "run_normalization_ablation",
]


def __getattr__(name: str) -> Any:
    if name == "run_explicitness_analysis":
        from recite.analysis.explicitness import run_explicitness_analysis

        return run_explicitness_analysis
    if name == "run_topology_analysis":
        from recite.analysis.topology import run_topology_analysis

        return run_topology_analysis
    if name == "run_fine_grained_score_distribution":
        from recite.analysis.fine_grained_scores import run_fine_grained_score_distribution

        return run_fine_grained_score_distribution
    if name == "run_paper_artifacts":
        from recite.analysis.paper_artifacts import run_paper_artifacts

        return run_paper_artifacts
    if name == "run_diversity_analysis":
        from recite.analysis.diversity import run_diversity_analysis

        return run_diversity_analysis
    if name == "run_cluster_performance_analysis":
        from recite.analysis.cluster_performance import run_cluster_performance_analysis

        return run_cluster_performance_analysis
    if name == "run_cost_estimate":
        from recite.analysis.costs import run_cost_estimate

        return run_cost_estimate
    if name == "run_normalization_ablation":
        from recite.analysis.normalization_ablation import run_normalization_ablation

        return run_normalization_ablation
    raise AttributeError(f"module 'recite.analysis' has no attribute {name!r}")
