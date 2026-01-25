"""Generate updated tables/figures for the ReCITE report from a local DB."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recite import load_dataset
from recite.helpers import (
    get_full_model_metrics,
    get_model_display_name,
    get_default_db_path,
    get_default_judge_model,
    get_default_output_dir,
)

def _lenient_explicitness(explicitness: float) -> float:
    """Lenient explicitness: use the overall explicitness score directly."""
    return explicitness


def _strictness(node_explicitness: dict[str, int]) -> float:
    if not node_explicitness:
        return 0.0
    absent = sum(1 for val in node_explicitness.values() if val == 3)
    return absent / len(node_explicitness)


def _write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _write_markdown_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(df.to_markdown(index=False))


def _generate_deterministic_table(db_path: str, task_type: str) -> pd.DataFrame:
    metrics = get_full_model_metrics(db_path, task_type=task_type)
    rows = []
    for model, m in metrics.items():
        rows.append(
            {
                "model": model,
                "node_precision_mean": m["node_precision"]["mean"],
                "node_precision_std": m["node_precision"]["std"],
                "node_recall_mean": m["node_recall"]["mean"],
                "node_recall_std": m["node_recall"]["std"],
                "edge_precision_mean": m["edge_precision"]["mean"],
                "edge_precision_std": m["edge_precision"]["std"],
                "edge_recall_mean": m["edge_recall"]["mean"],
                "edge_recall_std": m["edge_recall"]["std"],
                "f1_mean": m["f1"]["mean"],
                "f1_std": m["f1"]["std"],
                "shd_mean": m["shd"]["mean"],
                "shd_std": m["shd"]["std"],
                "normalized_shd_mean": m["normalized_shd"]["mean"],
                "normalized_shd_std": m["normalized_shd"]["std"],
                "n": m["sample_count"],
            }
        )
    return pd.DataFrame(rows).sort_values("f1_mean", ascending=False)


def _generate_fine_grained_strictness_heatmap(
    scores_df: pd.DataFrame,
    dataset_df: pd.DataFrame,
    out_path: Path,
    bins: list[float] | None = None,
    title: str = "F1 Score by Strictness",
    exclude_models: set[str] | None = None,
    invert_labels: bool = True,
) -> pd.DataFrame:
    """Generate heatmap of F1 scores vs strictness bins using fine-grained evaluations.

    Args:
        scores_df: DataFrame with columns: sample_id, model, f1
        dataset_df: DataFrame with columns: sample_id, strictness
        out_path: Path to save the figure
        bins: Custom bin edges (default: [0, 0.1, 0.5, 1.0])
        title: Title for the figure
        exclude_models: Set of model names to exclude
        invert_labels: If True, labels show 100%-x (for explicitness->strictness). If False, labels are direct.

    Returns:
        DataFrame with the pivot table data
    """
    merged = scores_df.merge(dataset_df[["sample_id", "strictness"]], on="sample_id", how="inner")

    if exclude_models:
        merged = merged[~merged["model"].isin(exclude_models)]

    # Apply display names
    merged["model"] = merged["model"].apply(get_model_display_name)

    if bins is None:
        bins = [0.0, 0.1, 0.5, 1.0]

    if invert_labels:
        # Labels show strictness level (100% - explicitness), so 0-10% explicitness becomes "90-100%"
        labels = [f"{int((1 - bins[i+1]) * 100)}-{int((1 - bins[i]) * 100)}%" for i in range(len(bins) - 1)]
    else:
        # Direct labels for data that's already strictness values
        labels = [f"{int(bins[i] * 100)}-{int(bins[i+1] * 100)}%" for i in range(len(bins) - 1)]
    merged["strictness_bin"] = pd.cut(merged["strictness"], bins=bins, labels=labels, include_lowest=True)

    pivot = (
        merged.groupby(["model", "strictness_bin"])["f1"]
        .mean()
        .reset_index()
        .pivot(index="model", columns="strictness_bin", values="f1")
    )
    # Reverse column order so most strict (hardest) is on left, least strict (easiest) on right
    pivot = pivot[pivot.columns[::-1]]

    # Sort by mean F1 (descending)
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(12, max(5, 0.5 * len(pivot))))
    im = ax.imshow(pivot.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    # Position colorbar at top right, flush with top and right of chart
    cbar = plt.colorbar(im, ax=ax, location='right', anchor=(0.0, 1.0), shrink=1.0, pad=0.02)
    cbar.ax.tick_params(labelsize=14)
    # No colorbar label - details in caption

    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=16, fontweight='bold')
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=18, fontweight='bold')
    # No x-axis or y-axis labels - details in caption
    ax.set_title(title, fontsize=18, fontweight='bold')

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()

    return pivot.reset_index()


def _generate_strictness_lines(
    scores_df: pd.DataFrame,
    out_path: Path,
    bin_size: float,
    title: str,
) -> pd.DataFrame:
    merged = scores_df.copy()
    bins = np.arange(0.0, 1.0 + bin_size, bin_size)
    labels = [f"{int(b * 100)}-{int((b + bin_size) * 100)}%" for b in bins[:-1]]
    merged["strictness_bin"] = pd.cut(merged["strictness"], bins=bins, labels=labels, include_lowest=True)

    grouped = (
        merged.groupby(["model", "strictness_bin"])["f1"]
        .mean()
        .reset_index()
    )

    plt.figure(figsize=(10, 6))
    for model, model_df in grouped.groupby("model"):
        plt.plot(model_df["strictness_bin"], model_df["f1"], marker="o", label=model)
    plt.xticks(rotation=45, ha="right")
    plt.xlabel("Strictness Bin")
    plt.ylabel("F1 Score")
    plt.title(title)
    plt.legend(fontsize="small", ncol=2)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()

    return grouped


def _generate_fine_grained_domain_radar(
    db_path: str,
    judge_model: str,
    task_type: str,
    out_path: Path,
    exclude_models: set[str] | None = None,
    min_samples: int = 50,
) -> pd.DataFrame:
    """Generate domain radar chart using fine-grained F1 scores."""
    import sqlite3
    import json
    import re
    import yaml
    from recite.dataset import _get_overall_scores

    try:
        from yaml import CSafeLoader as YAMLLoader
    except ImportError:
        from yaml import SafeLoader as YAMLLoader

    if exclude_models is None:
        exclude_models = set()

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute('''
        SELECT r.model, r.sample_id, e.evaluation_answer, cg.domains
        FROM benchmark_evaluations e
        JOIN benchmark_responses r ON e.response_id = r.id
        JOIN causal_graphs cg ON r.sample_id = cg.sample_id
        WHERE r.task_type = ?
        AND e.evaluator_type = ?
    ''', (task_type, f"fine_grained_{judge_model}"))

    rows = cursor.fetchall()
    conn.close()

    # Structure: {model: {domain: [f1_scores]}}
    from collections import defaultdict
    model_domain_scores = defaultdict(lambda: defaultdict(list))

    for model, sample_id, answer, domains_json in rows:
        if model in exclude_models:
            continue
        if not answer or not domains_json:
            continue

        try:
            domains = json.loads(domains_json)
            match = re.search(r'```yaml\s*(.*?)\s*```', answer, re.DOTALL)
            if match:
                fg = yaml.load(match.group(1), Loader=YAMLLoader)
            else:
                fg = yaml.load(answer, Loader=YAMLLoader)

            if not fg:
                continue

            scores = _get_overall_scores(fg)
            f1 = scores["overall_f1"]

            for domain in domains:
                if domain != "Economics & Public Policy":
                    model_domain_scores[model][domain].append(f1)
        except Exception:
            continue

    # Filter models with too few samples
    models_to_plot = [
        m for m in model_domain_scores.keys()
        if sum(len(v) for v in model_domain_scores[m].values()) >= min_samples
    ]

    # Domain order matching paper
    domains_list = [
        "Education",
        "Engineering & Technology",
        "Agriculture & Food Systems",
        "Environmental & Earth Sciences",
        "Medicine"
    ]
    # Display labels with newlines for long names
    domain_labels = [
        "Education",
        "Engineering &\nTechnology",
        "Agriculture &\nFood Systems",
        "Environmental &\nEarth Sciences",
        "Medicine"
    ]

    # Build data
    model_data = {}
    for model in models_to_plot:
        domain_means = []
        for domain in domains_list:
            scores = model_domain_scores[model].get(domain, [])
            domain_means.append(np.mean(scores) if scores else 0)
        model_data[model] = domain_means

    # Create radar chart
    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(polar=True))

    num_vars = len(domains_list)
    angles = [n / float(num_vars) * 2 * np.pi for n in range(num_vars)]
    angles += angles[:1]

    # Sort models by mean F1 (descending)
    sorted_models = sorted(model_data.items(), key=lambda x: np.mean(x[1]), reverse=True)

    # Use tab10 + tab20 for more distinct colors (tab10 has 10, need up to 11)
    tab10 = plt.cm.tab10.colors
    tab20 = plt.cm.tab20.colors
    colors = list(tab10) + [tab20[2], tab20[4], tab20[6]]  # Add extras if needed

    for idx, (model, means) in enumerate(sorted_models):
        values = means + means[:1]
        ax.plot(angles, values, 'o-', linewidth=4, markersize=10, label=get_model_display_name(model), color=colors[idx])
        ax.fill(angles, values, alpha=0.1, color=colors[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(domain_labels, size=22, fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], size=14, fontweight='bold')
    ax.set_title('Domain Performance by Model', size=26, fontweight='bold', y=1.08)

    # Put legend to the right, vertically centered with small gap from Education
    legend = ax.legend(loc='center left', bbox_to_anchor=(1.18, 0.5), ncol=1,
                       frameon=True, handlelength=1.0, markerscale=1.0, labelspacing=0.6,
                       borderpad=0.8, handletextpad=0.5)
    # Manually set legend text size
    for text in legend.get_texts():
        text.set_fontsize(16)
        text.set_fontweight('bold')
    legend.get_frame().set_linewidth(2)

    # Adjust subplot to make room for legend (increased from 0.55 since labels now split)
    plt.subplots_adjust(right=0.60)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.savefig(out_path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close()

    # Return data as DataFrame
    rows_out = []
    for model, means in model_data.items():
        for domain, mean_val in zip(domains_list, means):
            rows_out.append({"model": model, "domain": domain, "f1": mean_val})
    return pd.DataFrame(rows_out)


def _fine_grained_scores(
    db_path: str,
    judge_model: str,
    task_type: str,
) -> pd.DataFrame:
    """Load fine-grained evaluation scores from the database.

    Args:
        db_path: Path to the SQLite database
        judge_model: The fine-grained judge model (e.g., "deepseek/deepseek-v3.2")
        task_type: The task type to filter by

    Returns:
        DataFrame with columns: sample_id, model, f1
    """
    import sqlite3
    import yaml
    import re

    try:
        from yaml import CSafeLoader as YAMLLoader
    except ImportError:
        from yaml import SafeLoader as YAMLLoader

    from recite.dataset import _get_overall_scores

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute('''
        SELECT r.model, r.sample_id, e.evaluation_answer
        FROM benchmark_evaluations e
        JOIN benchmark_responses r ON e.response_id = r.id
        WHERE r.task_type = ?
        AND e.evaluator_type = ?
    ''', (task_type, f'fine_grained_{judge_model}'))

    rows_data = cursor.fetchall()
    conn.close()

    results = []
    for model, sample_id, answer in rows_data:
        if not answer:
            continue

        try:
            match = re.search(r'```yaml\s*(.*?)\s*```', answer, re.DOTALL)
            if match:
                fg = yaml.load(match.group(1), Loader=YAMLLoader)
            else:
                fg = yaml.load(answer, Loader=YAMLLoader)

            if not fg:
                continue

            scores = _get_overall_scores(fg)
            results.append({
                "sample_id": sample_id,
                "model": model,
                "f1": scores["overall_f1"],
            })
        except Exception:
            continue

    return pd.DataFrame(results)


def _generate_size_vs_explicitness(
    dataset_df: pd.DataFrame,
    out_path: Path,
    size_col: str = "text_length",
    x_label: str = "Characters",
    title: str = "Length vs Explicitness",
    explicitness_col: str = "explicitness",
) -> None:
    """Generate scatter plot of size metric vs explicitness.

    Args:
        dataset_df: DataFrame with columns: sample_id, size_col, explicitness_col
        out_path: Path to save the figure
        size_col: Column name for the size metric
        x_label: Label for x-axis
        title: Title for the plot
        explicitness_col: Column name for explicitness (default: "explicitness")
    """
    from scipy import stats

    x = np.log10(dataset_df[size_col].values)
    y = dataset_df[explicitness_col].values * 100  # Convert to percentage

    # Compute regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    r_squared = r_value ** 2

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(dataset_df[size_col], y, alpha=0.5, s=30, color='steelblue')

    # Plot regression line
    x_line = np.logspace(np.log10(dataset_df[size_col].min()),
                         np.log10(dataset_df[size_col].max()), 100)
    y_line = slope * np.log10(x_line) + intercept
    ax.plot(x_line, y_line, 'r-', linewidth=2, label=f'Best fit: y={slope:.2f}ln(x){intercept:+.2f}\n$R^2$={r_squared:.3f}')

    ax.set_xscale('log')
    ax.set_xlabel(x_label, fontsize=12, fontweight='bold')
    ax.set_ylabel('Level of Explicitness (%)', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.legend(loc='lower right', fontsize=10)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.savefig(out_path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close()


def _generate_judge_comparison(
    db_path: str,
    task_type: str,
    out_path: Path,
) -> pd.DataFrame:
    """Compare F1 scores across different fine-grained judges for the same samples.

    Args:
        db_path: Path to the SQLite database
        task_type: The task type to filter by
        out_path: Path to save the figure

    Returns:
        DataFrame with correlation statistics between judge pairs
    """
    import sqlite3
    import yaml
    import re
    from scipy import stats
    from collections import defaultdict

    try:
        from yaml import CSafeLoader as YAMLLoader
    except ImportError:
        from yaml import SafeLoader as YAMLLoader

    from recite.dataset import _get_overall_scores

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute('''
        SELECT r.model, r.sample_id, e.evaluator_type, e.evaluation_answer
        FROM benchmark_evaluations e
        JOIN benchmark_responses r ON e.response_id = r.id
        WHERE r.task_type = ?
        AND e.evaluator_type LIKE 'fine_grained_%'
    ''', (task_type,))

    rows = cursor.fetchall()
    conn.close()

    # Parse F1 scores: {(model, sample_id): {judge: f1}}
    scores = defaultdict(dict)
    judge_names = set()

    for model, sample_id, evaluator, answer in rows:
        if not answer:
            continue

        judge = evaluator.replace('fine_grained_', '')
        judge_names.add(judge)

        try:
            match = re.search(r'```yaml\s*(.*?)\s*```', answer, re.DOTALL)
            if match:
                fg = yaml.load(match.group(1), Loader=YAMLLoader)
            else:
                fg = yaml.load(answer, Loader=YAMLLoader)

            if not fg:
                continue

            f1 = _get_overall_scores(fg)["overall_f1"]
            scores[(model, sample_id)][judge] = f1

        except Exception:
            continue

    # Find all pairs with sufficient overlap
    judge_list = sorted(judge_names)
    pair_data = {}

    for i, j1 in enumerate(judge_list):
        for j2 in judge_list[i+1:]:
            j1_scores = []
            j2_scores = []

            for key, judge_scores in scores.items():
                if j1 in judge_scores and j2 in judge_scores:
                    j1_scores.append(judge_scores[j1])
                    j2_scores.append(judge_scores[j2])

            if len(j1_scores) >= 30:  # Minimum samples for meaningful comparison
                pair_data[(j1, j2)] = (np.array(j1_scores), np.array(j2_scores))

    # Create scatter plot matrix
    n_pairs = len(pair_data)
    if n_pairs == 0:
        return pd.DataFrame()

    # Determine grid size
    n_cols = min(3, n_pairs)
    n_rows = (n_pairs + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    if n_pairs == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)

    results = []
    for idx, ((j1, j2), (s1, s2)) in enumerate(sorted(pair_data.items())):
        row, col = idx // n_cols, idx % n_cols
        ax = axes[row, col]

        # Scatter plot
        ax.scatter(s1, s2, alpha=0.3, s=15)

        # Regression line
        corr, pval = stats.pearsonr(s1, s2)
        z = np.polyfit(s1, s2, 1)
        p = np.poly1d(z)
        x_line = np.linspace(0, 1, 100)
        ax.plot(x_line, p(x_line), 'r-', linewidth=2, alpha=0.8)

        # Labels
        j1_short = j1.split('/')[-1]
        j2_short = j2.split('/')[-1]
        ax.set_xlabel(f'{j1_short} F1', fontsize=10, fontweight='bold')
        ax.set_ylabel(f'{j2_short} F1', fontsize=10, fontweight='bold')
        ax.set_title(f'r={corr:.3f} (n={len(s1)})', fontsize=11, fontweight='bold')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)  # Identity line

        results.append({
            'judge_1': j1,
            'judge_2': j2,
            'n': len(s1),
            'correlation': corr,
            'p_value': pval,
            'mean_diff': np.mean(s1 - s2),
            'std_diff': np.std(s1 - s2),
        })

    # Hide unused axes
    for idx in range(n_pairs, n_rows * n_cols):
        row, col = idx // n_cols, idx % n_cols
        axes[row, col].set_visible(False)

    plt.suptitle('Fine-Grained Judge Agreement', fontsize=14, fontweight='bold')
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.savefig(out_path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close()

    return pd.DataFrame(results)


def _generate_judge_comparison_by_model(
    db_path: str,
    task_type: str,
    out_path: Path,
) -> pd.DataFrame:
    """Compare F1 scores across ALL fine-grained judge pairs, broken down by generation model.

    Args:
        db_path: Path to the SQLite database
        task_type: The task type to filter by
        out_path: Path to save the figure

    Returns:
        DataFrame with correlation statistics between all judge pairs per generation model
    """
    import sqlite3
    import yaml
    import re
    from scipy import stats
    from collections import defaultdict

    try:
        from yaml import CSafeLoader as YAMLLoader
    except ImportError:
        from yaml import SafeLoader as YAMLLoader

    from recite.dataset import _get_overall_scores

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute('''
        SELECT r.model, r.sample_id, e.evaluator_type, e.evaluation_answer
        FROM benchmark_evaluations e
        JOIN benchmark_responses r ON e.response_id = r.id
        WHERE r.task_type = ?
        AND e.evaluator_type LIKE 'fine_grained_%'
    ''', (task_type,))

    rows = cursor.fetchall()
    conn.close()

    # Parse F1 scores: {(model, sample_id): {judge: f1}}
    scores = defaultdict(dict)
    judge_names = set()

    for model, sample_id, evaluator, answer in rows:
        if not answer:
            continue

        judge = evaluator.replace('fine_grained_', '')
        judge_names.add(judge)

        try:
            match = re.search(r'```yaml\s*(.*?)\s*```', answer, re.DOTALL)
            if match:
                fg = yaml.load(match.group(1), Loader=YAMLLoader)
            else:
                fg = yaml.load(answer, Loader=YAMLLoader)

            if not fg:
                continue

            f1 = _get_overall_scores(fg)["overall_f1"]
            scores[(model, sample_id)][judge] = f1

        except Exception:
            continue

    # Get unique generation models and judges
    gen_models = sorted(set(key[0] for key in scores.keys()))
    judge_list = sorted(judge_names)

    # Compute correlation for ALL judge pairs x ALL generation models
    results = []
    for i, j1 in enumerate(judge_list):
        for j2 in judge_list[i+1:]:
            for gen_model in gen_models:
                j1_scores = []
                j2_scores = []

                for (model, sample_id), judge_scores in scores.items():
                    if model != gen_model:
                        continue
                    if j1 in judge_scores and j2 in judge_scores:
                        j1_scores.append(judge_scores[j1])
                        j2_scores.append(judge_scores[j2])

                if len(j1_scores) >= 10:  # Minimum for meaningful correlation
                    s1, s2 = np.array(j1_scores), np.array(j2_scores)
                    corr, pval = stats.pearsonr(s1, s2)
                    results.append({
                        'generation_model': gen_model,
                        'judge_1': j1,
                        'judge_2': j2,
                        'n': len(s1),
                        'correlation': corr,
                        'p_value': pval,
                        'mean_diff': np.mean(s1 - s2),
                        'std_diff': np.std(s1 - s2),
                    })

    df = pd.DataFrame(results)
    if df.empty:
        return df

    # Create a heatmap-style visualization
    # Rows = generation models, Columns = judge pairs
    judge_pairs = df[['judge_1', 'judge_2']].drop_duplicates().values.tolist()
    judge_pair_labels = [f"{j1.split('/')[-1]}\nvs\n{j2.split('/')[-1]}" for j1, j2 in judge_pairs]

    # Pivot for heatmap
    pivot_data = []
    for gen_model in gen_models:
        row = {'model': gen_model}
        for j1, j2 in judge_pairs:
            mask = (df['generation_model'] == gen_model) & (df['judge_1'] == j1) & (df['judge_2'] == j2)
            subset = df[mask]
            if len(subset) > 0:
                row[f"{j1} vs {j2}"] = subset.iloc[0]['correlation']
            else:
                row[f"{j1} vs {j2}"] = np.nan
        pivot_data.append(row)

    pivot_df = pd.DataFrame(pivot_data).set_index('model')

    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, max(6, len(gen_models) * 0.5)))

    # Only show models that have at least one valid correlation
    valid_models = pivot_df.dropna(how='all')
    if valid_models.empty:
        plt.close()
        return df

    im = ax.imshow(valid_models.values, cmap='RdYlGn', aspect='auto', vmin=0.5, vmax=1.0)

    # Labels
    model_labels = [get_model_display_name(m) for m in valid_models.index]
    ax.set_yticks(range(len(model_labels)))
    ax.set_yticklabels(model_labels, fontsize=10)
    ax.set_xticks(range(len(judge_pair_labels)))
    ax.set_xticklabels(judge_pair_labels, fontsize=9, ha='center')

    # Add correlation values as text
    for i in range(len(valid_models)):
        for j in range(len(judge_pairs)):
            val = valid_models.iloc[i, j]
            if not np.isnan(val):
                # Get n for this cell
                gen_model = valid_models.index[i]
                j1, j2 = judge_pairs[j]
                n_mask = (df['generation_model'] == gen_model) & (df['judge_1'] == j1) & (df['judge_2'] == j2)
                n = df[n_mask]['n'].values[0] if n_mask.any() else 0
                text_color = 'white' if val < 0.7 else 'black'
                ax.text(j, i, f'{val:.2f}\n(n={n})', ha='center', va='center',
                       fontsize=8, color=text_color)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Pearson Correlation', fontsize=10)

    ax.set_title('Fine-Grained Judge Agreement by Generation Model', fontsize=12, fontweight='bold')

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.savefig(out_path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close()

    return df


def _generate_reasoning_length_analysis(
    db_path: str,
    judge_model: str,
    task_type: str,
    out_path: Path,
    exclude_models: set[str] | None = None,
) -> pd.DataFrame:
    """Analyze correlation between reasoning trace length and F1 performance.

    Args:
        db_path: Path to the SQLite database
        judge_model: The fine-grained judge model
        task_type: The task type to filter by
        out_path: Path to save the output figure
        exclude_models: Models to exclude (e.g., synthetic/summarized reasoning)

    Returns:
        DataFrame with correlation statistics per model
    """
    import sqlite3
    import yaml
    import re
    from scipy import stats

    try:
        from yaml import CSafeLoader as YAMLLoader
    except ImportError:
        from yaml import SafeLoader as YAMLLoader

    from recite.dataset import _get_overall_scores

    if exclude_models is None:
        # Exclude models with synthetic/summarized reasoning
        exclude_models = {
            "openai/gpt-5.2",
            "openai/o3-mini",
            "google/gemini-3-pro-preview",
            "google/gemini-3-flash-preview",
        }

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute('''
        SELECT r.model, r.sample_id, r.response_reasoning, e.evaluation_answer
        FROM benchmark_responses r
        JOIN benchmark_evaluations e ON e.response_id = r.id
        WHERE r.task_type = ?
        AND e.evaluator_type = ?
        AND r.response_reasoning IS NOT NULL
        AND r.response_reasoning != ''
    ''', (task_type, f'fine_grained_{judge_model}'))

    rows = cursor.fetchall()
    conn.close()

    # Collect data per model
    from collections import defaultdict
    model_data = defaultdict(lambda: {'lengths': [], 'f1s': []})

    for model, sample_id, reasoning, eval_answer in rows:
        if model in exclude_models:
            continue
        if not eval_answer:
            continue

        try:
            match = re.search(r'```yaml\s*(.*?)\s*```', eval_answer, re.DOTALL)
            if match:
                fg = yaml.load(match.group(1), Loader=YAMLLoader)
            else:
                fg = yaml.load(eval_answer, Loader=YAMLLoader)

            if not fg:
                continue

            scores = _get_overall_scores(fg)
            f1 = scores["overall_f1"]
            reasoning_len = len(reasoning)

            model_data[model]['lengths'].append(reasoning_len)
            model_data[model]['f1s'].append(f1)

        except Exception:
            continue

    # Compute statistics
    results = []
    for model, data in model_data.items():
        if len(data['lengths']) < 10:
            continue

        lengths = np.array(data['lengths'])
        f1s = np.array(data['f1s'])
        corr, pval = stats.pearsonr(lengths, f1s)

        results.append({
            'model': model,
            'display_name': get_model_display_name(model),
            'n': len(lengths),
            'avg_length': np.mean(lengths),
            'avg_f1': np.mean(f1s),
            'correlation': corr,
            'p_value': pval,
            'significant': pval < 0.05,
        })

    df = pd.DataFrame(results).sort_values('avg_f1', ascending=False)

    # Generate grouped bar chart with reasoning length bins
    # Bin reasoning lengths into quartiles per model, then aggregate
    bin_labels = ['Q1\n(shortest)', 'Q2', 'Q3', 'Q4\n(longest)']

    # Collect binned data
    binned_data = []
    for model, data in model_data.items():
        if len(data['lengths']) < 10:
            continue

        lengths = np.array(data['lengths'])
        f1s = np.array(data['f1s'])

        # Create quartile bins based on this model's length distribution
        quartiles = np.percentile(lengths, [0, 25, 50, 75, 100])
        for i in range(4):
            mask = (lengths >= quartiles[i]) & (lengths <= quartiles[i + 1])
            if i < 3:  # Exclude upper bound except for last bin
                mask = (lengths >= quartiles[i]) & (lengths < quartiles[i + 1])
            bin_f1s = f1s[mask]
            if len(bin_f1s) > 0:
                binned_data.append({
                    'model': get_model_display_name(model),
                    'bin': bin_labels[i],
                    'f1_mean': np.mean(bin_f1s),
                    'f1_std': np.std(bin_f1s),
                    'n': len(bin_f1s),
                })

    binned_df = pd.DataFrame(binned_data)

    # Create grouped bar chart
    fig, ax = plt.subplots(figsize=(14, 7))

    models_sorted = df['display_name'].tolist()
    x = np.arange(len(bin_labels))
    width = 0.12
    n_models = len(models_sorted)

    colors = plt.cm.tab10.colors

    for idx, model in enumerate(models_sorted):
        model_bins = binned_df[binned_df['model'] == model]
        offsets = x + (idx - n_models / 2 + 0.5) * width

        means = []
        stds = []
        for bin_label in bin_labels:
            bin_data = model_bins[model_bins['bin'] == bin_label]
            if not bin_data.empty:
                means.append(bin_data['f1_mean'].values[0])
                stds.append(bin_data['f1_std'].values[0])
            else:
                means.append(0)
                stds.append(0)

        ax.bar(offsets, means, width, label=model, color=colors[idx % len(colors)],
               yerr=stds, capsize=2, error_kw={'linewidth': 1})

    ax.set_xlabel('Reasoning Trace Length Quartile', fontsize=14, fontweight='bold')
    ax.set_ylabel('F1 Score', fontsize=14, fontweight='bold')
    ax.set_title('F1 Score by Reasoning Trace Length Quartile', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels, fontsize=12, fontweight='bold')
    ax.set_ylim(0, 0.8)
    ax.legend(loc='upper left', fontsize=10, frameon=True)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.savefig(out_path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close()

    return df


def _generate_fine_grained_size_quartile_table(
    scores_df: pd.DataFrame,
    dataset_df: pd.DataFrame,
    include_models: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Generate Table 4: Effect of size on performance (top - bottom quartile) using fine-grained F1.

    Args:
        scores_df: DataFrame with columns: sample_id, model, f1
        dataset_df: DataFrame with columns: sample_id, text_length, num_edges, num_nodes
        include_models: Dict mapping model API names to display names. If None, includes all models.

    Returns:
        DataFrame with columns: model, text_length, text_length_std, num_edges, num_edges_std, num_nodes, num_nodes_std
    """
    merged = scores_df.merge(dataset_df, on="sample_id", how="inner")
    rows = []

    models_to_process = merged["model"].unique() if include_models is None else include_models.keys()

    for model in models_to_process:
        model_df = merged[merged["model"] == model]
        if len(model_df) < 4:
            continue

        display_name = include_models.get(model, model) if include_models else model
        row = {"model": display_name}

        for metric in ("text_length", "num_edges", "num_nodes"):
            q1 = model_df[metric].quantile(0.25)
            q3 = model_df[metric].quantile(0.75)
            bottom = model_df[model_df[metric] <= q1]["f1"]
            top = model_df[model_df[metric] >= q3]["f1"]
            diff = top.mean() - bottom.mean()
            pooled_std = pd.concat([top, bottom]).std()
            row[metric] = diff
            row[f"{metric}_std"] = pooled_std

        rows.append(row)

    return pd.DataFrame(rows).sort_values("text_length", ascending=False)


def run_paper_artifacts(
    db_path: str | Path | None = None,
    out_dir: str | Path = get_default_output_dir("paper_artifacts"),
    judge_model: str = get_default_judge_model(),
    task_type: str = "causal_graph_generation",
) -> None:
    """Generate report artifacts (tables + figures) from a local DB."""
    db_path = str(db_path or get_default_db_path())
    out_dir = Path(out_dir)

    dataset = load_dataset()
    dataset_df = pd.DataFrame(
        {
            "sample_id": [s.id for s in dataset],
            "text_length": [len(s.input_text) for s in dataset],
            "num_nodes": [s.num_nodes for s in dataset],
            "num_edges": [s.num_edges for s in dataset],
            "domains": [s.domains for s in dataset],
            "explicitness": [_lenient_explicitness(s.explicitness) for s in dataset],
            "strictness": [_strictness(s.node_explicitness) for s in dataset],
        }
    )

    fg_scores = _fine_grained_scores(db_path, judge_model, task_type)
    if fg_scores.empty:
        raise SystemExit("No fine-grained scores found for the specified model/task.")

    # Deterministic table
    det_table = _generate_deterministic_table(db_path, task_type)
    _write_table(det_table, out_dir / "table_deterministic.csv")
    _write_markdown_table(det_table, out_dir / "table_deterministic.md")

    # Size quartile differences (fine-grained F1)
    size_table = _generate_fine_grained_size_quartile_table(fg_scores, dataset_df)
    _write_table(size_table, out_dir / "table_size_quartiles.csv")
    _write_markdown_table(size_table, out_dir / "table_size_quartiles.md")

    # Explicitness heatmap (lenient) using fine-grained F1
    heatmap_df = _generate_fine_grained_strictness_heatmap(
        fg_scores,
        dataset_df[["sample_id", "explicitness"]].rename(columns={"explicitness": "strictness"}),
        out_dir / "level_of_explicitness_lenient.png",
        bins=[0.0, 0.1, 0.5, 1.0],
        title="F1 Score by Explicitness",
        exclude_models={"meta-llama/llama-3.1-8b-instruct", "openai/o3-mini", "Qwen/Qwen2.5-7B"},
    )
    _write_table(heatmap_df, out_dir / "level_of_explicitness_lenient.csv")

    # Explicitness heatmap (strict) using fine-grained F1
    # Note: strictness is already 0 (no strictness) to 1 (full strictness)
    # so we don't invert labels
    strict_heatmap_df = _generate_fine_grained_strictness_heatmap(
        fg_scores,
        dataset_df[["sample_id", "strictness"]].rename(columns={"strictness": "strictness"}),
        out_dir / "level_of_explicitness_strict.png",
        bins=[0.0, 0.1, 0.5, 1.0],
        title="F1 Score by Explicitness",
        exclude_models={"meta-llama/llama-3.1-8b-instruct", "openai/o3-mini", "Qwen/Qwen2.5-7B"},
        invert_labels=False,
    )
    _write_table(strict_heatmap_df, out_dir / "level_of_explicitness_strict.csv")

    # Strictness (20% bins) - line chart
    strict_df = fg_scores.merge(
        dataset_df[["sample_id", "strictness"]].rename(columns={"strictness": "strictness"}),
        on="sample_id",
        how="left",
    )
    strict_lines_df = _generate_strictness_lines(
        strict_df,
        out_dir / "figure_strictness_20pct.png",
        bin_size=0.2,
        title="Average F1 scores by strictness bin (20%)",
    )
    _write_table(strict_lines_df, out_dir / "figure_strictness_20pct.csv")

    # Domain radar
    domain_df = _generate_fine_grained_domain_radar(
        db_path,
        judge_model,
        task_type,
        out_dir / "figure_domain_radar.png",
        exclude_models={"meta-llama/llama-3.1-8b-instruct", "openai/o3-mini", "Qwen/Qwen2.5-7B"},
    )
    _write_table(domain_df, out_dir / "figure_domain_radar.csv")

    # Length vs Explicitness scatter plot (Figure 3 - main paper, lenient)
    _generate_size_vs_explicitness(
        dataset_df,
        out_dir / "figure_length_vs_explicitness.png",
        size_col="text_length",
        x_label="Characters",
        title="Length vs Explicitness",
    )

    # Appendix: strict definition versions
    # For strict, we need to convert strictness to explicitness_strict (1 - strictness)
    dataset_df["explicitness_strict"] = 1 - dataset_df["strictness"]

    # Length vs Explicitness (strict - for appendix)
    _generate_size_vs_explicitness(
        dataset_df,
        out_dir / "figure_length_vs_explicitness_strict.png",
        size_col="text_length",
        x_label="Characters",
        title="Length vs Explicitness (Strict)",
        explicitness_col="explicitness_strict",
    )

    # Edges vs Explicitness (strict - for appendix)
    _generate_size_vs_explicitness(
        dataset_df,
        out_dir / "figure_edges_vs_explicitness_strict.png",
        size_col="num_edges",
        x_label="Number of Edges",
        title="Edges vs Explicitness (Strict)",
        explicitness_col="explicitness_strict",
    )

    # Judge comparison analysis
    judge_df = _generate_judge_comparison(
        db_path,
        task_type,
        out_dir / "figure_judge_comparison.png",
    )
    _write_table(judge_df, out_dir / "table_judge_comparison.csv")
    _write_markdown_table(judge_df, out_dir / "table_judge_comparison.md")

    # Judge comparison broken down by generation model
    judge_by_model_df = _generate_judge_comparison_by_model(
        db_path,
        task_type,
        out_dir / "figure_judge_comparison_by_model.png",
    )
    _write_table(judge_by_model_df, out_dir / "table_judge_comparison_by_model.csv")
    _write_markdown_table(judge_by_model_df, out_dir / "table_judge_comparison_by_model.md")

    # Reasoning trace length analysis (using fine-grained judge)
    reasoning_df = _generate_reasoning_length_analysis(
        db_path,
        judge_model,
        task_type,
        out_dir / "figure_reasoning_length.png",
    )
    _write_table(reasoning_df, out_dir / "table_reasoning_length.csv")
    _write_markdown_table(reasoning_df, out_dir / "table_reasoning_length.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate updated report artifacts from DB")
    parser.add_argument("--db", default=get_default_db_path())
    parser.add_argument("--out-dir", default=get_default_output_dir("paper_artifacts"))
    parser.add_argument("--judge-model", default=get_default_judge_model())
    parser.add_argument("--task-type", default="causal_graph_generation")
    args = parser.parse_args()

    run_paper_artifacts(
        db_path=args.db,
        out_dir=args.out_dir,
        judge_model=args.judge_model,
        task_type=args.task_type,
    )


if __name__ == "__main__":
    main()
