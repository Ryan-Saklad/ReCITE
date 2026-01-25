"""Explicitness analysis for ReCITE causal graphs."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import statistics

import numpy as np

from recite.dataset import load_dataset
from recite.helpers import get_default_output_dir

EXPLICITNESS_LABELS = {
    1: "Explicit",
    2: "Implicit",
    3: "Absent",
}

EXPLICITNESS_COLORS = {
    1: "#2ecc71",  # Green
    2: "#f39c12",  # Orange
    3: "#e74c3c",  # Red
}


def compute_explicitness_stats(dataset) -> tuple[Counter, list[dict]]:
    """Compute explicitness statistics across all samples.

    Returns:
        total_counts: Counter of explicitness values across all nodes
        sample_breakdowns: List of per-sample breakdown dicts
    """
    total_counts = Counter()
    sample_breakdowns: list[dict] = []

    for idx, sample in enumerate(dataset):
        sample_count = Counter(sample.node_explicitness.values())
        total_counts.update(sample_count)
        total_nodes = sum(sample_count.values())

        sample_breakdowns.append({
            "idx": idx,
            "total": total_nodes,
            1: sample_count.get(1, 0),
            2: sample_count.get(2, 0),
            3: sample_count.get(3, 0),
        })

    return total_counts, sample_breakdowns


def print_overall_distribution(total_counts: Counter) -> None:
    """Print overall node explicitness distribution."""
    print("## Overall Node Explicitness Distribution\n")

    total = sum(total_counts.values())
    for val in sorted(total_counts.keys()):
        count = total_counts[val]
        pct = 100 * count / total
        label = EXPLICITNESS_LABELS.get(val, f"Unknown({val})")
        print(f"{label} ({val}): {count:,} nodes ({pct:.1f}%)")

    print(f"\nTotal nodes: {total:,}")


def print_per_sample_stats(sample_breakdowns: list[dict]) -> None:
    """Print per-sample breakdown statistics."""
    print("\n## Per-Sample Breakdown\n")

    pct_explicit = [100 * b[1] / b["total"] for b in sample_breakdowns if b["total"] > 0]
    pct_implicit = [100 * b[2] / b["total"] for b in sample_breakdowns if b["total"] > 0]
    pct_absent = [100 * b[3] / b["total"] for b in sample_breakdowns if b["total"] > 0]

    print("| Category | Mean % | Std % | Min % | Max % |")
    print("|----------|--------|-------|-------|-------|")
    print(
        "| Explicit | "
        f"{statistics.mean(pct_explicit):.1f} | {statistics.stdev(pct_explicit):.1f} | "
        f"{min(pct_explicit):.1f} | {max(pct_explicit):.1f} |"
    )
    print(
        "| Implicit | "
        f"{statistics.mean(pct_implicit):.1f} | {statistics.stdev(pct_implicit):.1f} | "
        f"{min(pct_implicit):.1f} | {max(pct_implicit):.1f} |"
    )
    print(
        "| Absent | "
        f"{statistics.mean(pct_absent):.1f} | {statistics.stdev(pct_absent):.1f} | "
        f"{min(pct_absent):.1f} | {max(pct_absent):.1f} |"
    )

    print("\n## Distribution of % Explicit Across Samples\n")
    explicit_pcts = sorted(pct_explicit)
    print(f"Q1 (25th): {np.percentile(explicit_pcts, 25):.1f}%")
    print(f"Median:    {np.percentile(explicit_pcts, 50):.1f}%")
    print(f"Q3 (75th): {np.percentile(explicit_pcts, 75):.1f}%")

    print("\n## Key Statistics\n")
    fully_explicit = sum(1 for b in sample_breakdowns if b[1] == b["total"])
    has_absent = sum(1 for b in sample_breakdowns if b[3] > 0)
    print(
        f"Samples with 100% explicit: {fully_explicit} "
        f"({100 * fully_explicit / len(sample_breakdowns):.1f}%)"
    )
    print(
        f"Samples with any absent nodes: {has_absent} "
        f"({100 * has_absent / len(sample_breakdowns):.1f}%)"
    )


def create_visualizations(
    total_counts: Counter,
    sample_breakdowns: list[dict],
    output_path: Path,
) -> None:
    """Generate visualization figures for explicitness distribution."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for explicitness figures. Install matplotlib to save plots."
        ) from exc

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    labels = [EXPLICITNESS_LABELS[k] for k in sorted(total_counts.keys())]
    sizes = [total_counts[k] for k in sorted(total_counts.keys())]
    colors = [EXPLICITNESS_COLORS[k] for k in sorted(total_counts.keys())]
    explode = (0.02, 0.02, 0.02)

    ax1 = axes[0]
    total = sum(sizes)
    ax1.pie(
        sizes,
        explode=explode,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
    )
    ax1.set_title(f"Overall Node Explicitness Distribution\n(N = {total:,} nodes)", fontsize=12)

    ax2 = axes[1]

    sorted_data = sorted(
        sample_breakdowns,
        key=lambda x: x[1] / x["total"] if x["total"] > 0 else 0,
    )
    x = np.arange(len(sorted_data))

    explicit_vals = [100 * d[1] / d["total"] if d["total"] > 0 else 0 for d in sorted_data]
    implicit_vals = [100 * d[2] / d["total"] if d["total"] > 0 else 0 for d in sorted_data]
    absent_vals = [100 * d[3] / d["total"] if d["total"] > 0 else 0 for d in sorted_data]

    ax2.bar(x, explicit_vals, color=EXPLICITNESS_COLORS[1], label="Explicit", width=1.0)
    ax2.bar(
        x,
        implicit_vals,
        bottom=explicit_vals,
        color=EXPLICITNESS_COLORS[2],
        label="Implicit",
        width=1.0,
    )
    ax2.bar(
        x,
        absent_vals,
        bottom=[e + i for e, i in zip(explicit_vals, implicit_vals)],
        color=EXPLICITNESS_COLORS[3],
        label="Absent",
        width=1.0,
    )

    ax2.set_xlabel("Samples (sorted by % explicit)", fontsize=11)
    ax2.set_ylabel("Percentage of Nodes", fontsize=11)
    ax2.set_title(
        f"Per-Sample Explicitness Breakdown\n(N = {len(sorted_data)} samples)",
        fontsize=12,
    )
    ax2.legend(loc="upper left")
    ax2.set_xlim(-0.5, len(sorted_data) - 0.5)
    ax2.set_ylim(0, 100)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure to {output_path}")


def run_explicitness_analysis(
    output_dir: Path | None = None,
    save_figures: bool = True,
) -> tuple[Counter, list[dict]]:
    """Run explicitness analysis and optionally save plots."""
    dataset = load_dataset()
    print("Loading ReCITE dataset...")
    print(f"Analyzing {len(dataset)} samples...\n")

    total_counts, sample_breakdowns = compute_explicitness_stats(dataset)

    print_overall_distribution(total_counts)
    print(f"Total samples: {len(dataset)}")
    print(f"Avg nodes/sample: {sum(total_counts.values()) / len(dataset):.1f}")
    print_per_sample_stats(sample_breakdowns)

    if save_figures:
        target_dir = output_dir or Path(get_default_output_dir("explicitness"))
        create_visualizations(
            total_counts,
            sample_breakdowns,
            target_dir / "explicitness_breakdown.png",
        )

    return total_counts, sample_breakdowns
