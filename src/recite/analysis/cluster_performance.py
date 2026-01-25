"""Analyze ReCITE benchmark performance by embedding-based clusters.

This script:
1. Clusters ReCITE paper embeddings using k-means and HDBSCAN
2. Computes F1 scores by cluster
3. Characterizes clusters by OpenAlex fields
4. Generates visualizations and statistical analysis
"""
import json
import sqlite3
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from recite.helpers import (
    get_default_db_path,
    get_default_judge_model,
    get_default_output_dir,
)

try:
    import hdbscan
    HAS_HDBSCAN = True
except ImportError:
    HAS_HDBSCAN = False

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

# Defaults (overridden in run_cluster_performance_analysis)
DEFAULT_OUTPUT_DIR = Path(get_default_output_dir("diversity"))


def load_embeddings(embeddings_path: Path, db_path: Path) -> tuple[np.ndarray, list[int]]:
    """Load cached embeddings and sample IDs.

    Note: Embeddings were generated in sample_id order from the database,
    so we load sample_ids from the DB in the same order.
    """
    data = np.load(embeddings_path)
    embeddings = data['recite_embeddings']

    # Get sample IDs in the same order embeddings were created
    conn = sqlite3.connect(db_path)
    rows = conn.execute('SELECT sample_id FROM causal_graphs ORDER BY sample_id').fetchall()
    conn.close()
    sample_ids = [r[0] for r in rows]

    assert len(sample_ids) == len(embeddings), f"Mismatch: {len(sample_ids)} samples, {len(embeddings)} embeddings"
    return embeddings, sample_ids


def load_openalex_topics(topics_path: Path) -> dict:
    """Load cached OpenAlex topic data."""
    with open(topics_path) as f:
        return json.load(f)


def load_f1_scores(
    db_path: Path,
    judge_model: str = get_default_judge_model(),
    task_type: str = "causal_graph_generation",
) -> pd.DataFrame:
    """Load fine-grained F1 scores from database.

    Returns DataFrame with columns: sample_id, model, f1
    """
    import yaml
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

    rows = cursor.fetchall()
    conn.close()

    results = []
    for model, sample_id, answer in rows:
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


def compute_sample_mean_f1(scores_df: pd.DataFrame) -> dict[int, float]:
    """Compute mean F1 per sample across all models."""
    return scores_df.groupby('sample_id')['f1'].mean().to_dict()


def find_optimal_k(embeddings: np.ndarray, k_range: range = range(4, 9)) -> tuple[int, dict]:
    """Find optimal k for k-means using silhouette score."""
    results = {}
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        score = silhouette_score(embeddings, labels)
        results[k] = score
        print(f"  k={k}: silhouette={score:.4f}")

    optimal_k = max(results, key=results.get)
    return optimal_k, results


def cluster_kmeans(embeddings: np.ndarray, k: int) -> np.ndarray:
    """Cluster embeddings using k-means."""
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    return kmeans.fit_predict(embeddings)


def cluster_hdbscan(embeddings: np.ndarray, min_cluster_size: int = 15) -> np.ndarray:
    """Cluster embeddings using HDBSCAN."""
    if not HAS_HDBSCAN:
        return None
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=5)
    return clusterer.fit_predict(embeddings)


def compute_cluster_stats(
    labels: np.ndarray,
    sample_ids: list[int],
    sample_f1: dict[int, float],
) -> pd.DataFrame:
    """Compute F1 statistics per cluster."""
    cluster_data = []

    for cluster_id in sorted(set(labels)):
        if cluster_id == -1:  # HDBSCAN noise
            continue

        mask = labels == cluster_id
        cluster_samples = [sid for sid, m in zip(sample_ids, mask) if m]
        f1_values = [sample_f1[sid] for sid in cluster_samples if sid in sample_f1]

        if f1_values:
            cluster_data.append({
                'cluster': cluster_id,
                'n_samples': len(cluster_samples),
                'n_with_f1': len(f1_values),
                'mean_f1': np.mean(f1_values),
                'std_f1': np.std(f1_values),
                'min_f1': np.min(f1_values),
                'max_f1': np.max(f1_values),
            })

    return pd.DataFrame(cluster_data)


def characterize_clusters(
    labels: np.ndarray,
    sample_ids: list[int],
    topics: dict,
) -> dict[int, dict]:
    """Characterize each cluster by dominant OpenAlex fields."""
    cluster_info = {}

    for cluster_id in sorted(set(labels)):
        if cluster_id == -1:
            continue

        mask = labels == cluster_id
        cluster_samples = [sid for sid, m in zip(sample_ids, mask) if m]

        field_counts = Counter()
        domain_counts = Counter()
        topic_counts = Counter()

        for sid in cluster_samples:
            t = topics.get(str(sid), {})
            if t.get('primary_field'):
                field_counts[t['primary_field']] += 1
            if t.get('primary_domain'):
                domain_counts[t['primary_domain']] += 1
            if t.get('primary_topic'):
                topic_counts[t['primary_topic']] += 1

        # Get top fields
        top_fields = field_counts.most_common(3)
        top_domain = domain_counts.most_common(1)

        # Create interpretable label
        if top_fields:
            dominant_field = top_fields[0][0]
            # Shorten field name
            short_name = dominant_field.split(',')[0].strip()
            if len(short_name) > 25:
                short_name = short_name[:22] + '...'
        else:
            short_name = f"Cluster {cluster_id}"

        cluster_info[cluster_id] = {
            'label': short_name,
            'top_fields': top_fields,
            'top_domain': top_domain[0] if top_domain else None,
            'top_topics': topic_counts.most_common(5),
            'n_samples': len(cluster_samples),
        }

    return cluster_info


def run_statistical_tests(
    labels: np.ndarray,
    sample_ids: list[int],
    sample_f1: dict[int, float],
) -> dict:
    """Run ANOVA and Kruskal-Wallis tests for cluster differences."""
    # Group F1 values by cluster
    groups = {}
    for sid, label in zip(sample_ids, labels):
        if label == -1:  # Skip noise
            continue
        if sid in sample_f1:
            groups.setdefault(label, []).append(sample_f1[sid])

    # Filter to clusters with enough samples
    groups = {k: v for k, v in groups.items() if len(v) >= 5}

    if len(groups) < 2:
        return {'error': 'Not enough clusters with sufficient samples'}

    group_values = list(groups.values())

    # ANOVA
    f_stat, anova_p = stats.f_oneway(*group_values)

    # Kruskal-Wallis (non-parametric)
    h_stat, kw_p = stats.kruskal(*group_values)

    # Effect size (eta-squared for ANOVA)
    all_values = [v for g in group_values for v in g]
    ss_between = sum(len(g) * (np.mean(g) - np.mean(all_values))**2 for g in group_values)
    ss_total = sum((v - np.mean(all_values))**2 for v in all_values)
    eta_squared = ss_between / ss_total if ss_total > 0 else 0

    return {
        'anova_f': f_stat,
        'anova_p': anova_p,
        'kruskal_h': h_stat,
        'kruskal_p': kw_p,
        'eta_squared': eta_squared,
        'n_clusters': len(groups),
        'n_samples': len(all_values),
    }


def plot_f1_by_cluster(
    stats_df: pd.DataFrame,
    cluster_info: dict,
    out_path: Path,
    title: str = "F1 Score by Embedding Cluster",
) -> None:
    """Generate bar chart of F1 by cluster with error bars."""
    fig, ax = plt.subplots(figsize=(12, 6))

    # Sort by mean F1
    stats_df = stats_df.sort_values('mean_f1', ascending=True)

    # Get labels
    labels = [cluster_info[c]['label'] for c in stats_df['cluster']]
    x = np.arange(len(labels))

    bars = ax.barh(x, stats_df['mean_f1'], xerr=stats_df['std_f1'],
                   capsize=3, color='steelblue', edgecolor='black', alpha=0.8)

    ax.set_yticks(x)
    ax.set_yticklabels(labels)
    ax.set_xlabel('Mean F1 Score')
    ax.set_title(title)
    ax.set_xlim(0, 1)

    # Add sample counts
    for i, (_, row) in enumerate(stats_df.iterrows()):
        ax.text(row['mean_f1'] + row['std_f1'] + 0.02, i,
                f"n={row['n_samples']}", va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def plot_cluster_umap(
    embeddings: np.ndarray,
    labels: np.ndarray,
    cluster_info: dict,
    out_path: Path,
) -> None:
    """Generate UMAP visualization colored by cluster."""
    if not HAS_UMAP:
        print("Skipping UMAP visualization (umap-learn not installed)")
        return

    # Check if we have cached UMAP coordinates
    umap_cache = out_path.parent / 'umap_coords_cache.npz'
    if umap_cache.exists():
        data = np.load(umap_cache)
        coords = data['recite_coords']
        print("Loaded cached UMAP coordinates")
    else:
        print("Computing UMAP projection...")
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
        coords = reducer.fit_transform(embeddings)
        np.savez(umap_cache, recite_coords=coords)

    fig, ax = plt.subplots(figsize=(10, 8))

    # Get unique clusters (excluding noise)
    unique_clusters = sorted([c for c in set(labels) if c != -1])
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_clusters)))

    for cluster_id, color in zip(unique_clusters, colors):
        mask = labels == cluster_id
        label = cluster_info[cluster_id]['label']
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=[color], label=f"{label} (n={mask.sum()})",
                   alpha=0.7, s=40)

    # Plot noise points if any
    noise_mask = labels == -1
    if noise_mask.any():
        ax.scatter(coords[noise_mask, 0], coords[noise_mask, 1],
                   c='gray', label=f"Noise (n={noise_mask.sum()})",
                   alpha=0.3, s=20)

    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.set_title('ReCITE Papers by Embedding Cluster')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def generate_report(
    kmeans_stats: pd.DataFrame,
    kmeans_info: dict,
    kmeans_tests: dict,
    hdbscan_stats: pd.DataFrame | None,
    hdbscan_info: dict | None,
    hdbscan_tests: dict | None,
    silhouette_results: dict,
    optimal_k: int,
    out_path: Path,
) -> None:
    """Generate markdown report."""
    with open(out_path, 'w') as f:
        f.write("# Cluster-Based Performance Analysis\n\n")

        f.write("## Clustering Methods\n\n")
        f.write("### K-Means Clustering\n\n")
        f.write(f"- Optimal k (by silhouette score): {optimal_k}\n")
        f.write("- Silhouette scores by k:\n")
        for k, score in sorted(silhouette_results.items()):
            marker = " **(selected)**" if k == optimal_k else ""
            f.write(f"  - k={k}: {score:.4f}{marker}\n")

        if HAS_HDBSCAN and hdbscan_stats is not None:
            n_hdbscan = len(hdbscan_info)
            f.write(f"\n### HDBSCAN Clustering\n\n")
            f.write(f"- Clusters found: {n_hdbscan}\n")

        # K-means results table
        f.write("\n## K-Means Cluster Performance\n\n")
        f.write("| Cluster | N | Top Field | Mean F1 | Std F1 |\n")
        f.write("|---------|---|-----------|---------|--------|\n")

        for _, row in kmeans_stats.sort_values('mean_f1', ascending=False).iterrows():
            info = kmeans_info[row['cluster']]
            f.write(f"| {info['label']} | {row['n_samples']} | ")
            top_field = info['top_fields'][0][0] if info['top_fields'] else 'N/A'
            f.write(f"{top_field[:30]} | {row['mean_f1']:.3f} | {row['std_f1']:.3f} |\n")

        # Detailed cluster characterization
        f.write("\n## Cluster Characterization\n\n")
        for cluster_id in sorted(kmeans_info.keys()):
            info = kmeans_info[cluster_id]
            f.write(f"### Cluster {cluster_id}: {info['label']}\n\n")
            f.write(f"- Samples: {info['n_samples']}\n")
            if info['top_domain']:
                f.write(f"- Primary domain: {info['top_domain'][0]} ({info['top_domain'][1]} papers)\n")
            f.write("- Top fields:\n")
            for field, count in info['top_fields']:
                f.write(f"  - {field}: {count}\n")
            f.write("\n")

        # Statistical tests
        f.write("## Statistical Analysis\n\n")
        f.write("### K-Means Clusters\n\n")
        if 'error' in kmeans_tests:
            f.write(f"Error: {kmeans_tests['error']}\n")
        else:
            f.write(f"- ANOVA: F={kmeans_tests['anova_f']:.3f}, p={kmeans_tests['anova_p']:.4f}\n")
            f.write(f"- Kruskal-Wallis: H={kmeans_tests['kruskal_h']:.3f}, p={kmeans_tests['kruskal_p']:.4f}\n")
            f.write(f"- Effect size (eta-squared): {kmeans_tests['eta_squared']:.4f}\n")

            sig = "significant" if kmeans_tests['kruskal_p'] < 0.05 else "not significant"
            f.write(f"\n**Interpretation**: Cluster differences are {sig} (p < 0.05).\n")

            if kmeans_tests['eta_squared'] < 0.01:
                effect = "negligible"
            elif kmeans_tests['eta_squared'] < 0.06:
                effect = "small"
            elif kmeans_tests['eta_squared'] < 0.14:
                effect = "medium"
            else:
                effect = "large"
            f.write(f"Effect size is {effect}.\n")

        # Key finding
        f.write("\n## Key Finding\n\n")
        best = kmeans_stats.loc[kmeans_stats['mean_f1'].idxmax()]
        worst = kmeans_stats.loc[kmeans_stats['mean_f1'].idxmin()]
        best_label = kmeans_info[best['cluster']]['label']
        worst_label = kmeans_info[worst['cluster']]['label']

        f.write(f"- Highest performing cluster: **{best_label}** (F1={best['mean_f1']:.3f})\n")
        f.write(f"- Lowest performing cluster: **{worst_label}** (F1={worst['mean_f1']:.3f})\n")
        f.write(f"- Performance gap: {best['mean_f1'] - worst['mean_f1']:.3f}\n")

        if 'error' not in kmeans_tests:
            if kmeans_tests['kruskal_p'] < 0.05:
                f.write("\nSemanticall similar papers (by embedding) show **significantly different** difficulty levels.\n")
            else:
                f.write("\nDifficulty appears to vary **orthogonally** to semantic topic clusters.\n")

    print(f"Saved: {out_path}")


def run_cluster_performance_analysis(
    db_path: str | Path | None = None,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    judge_model: str = get_default_judge_model(),
    task_type: str = "causal_graph_generation",
) -> None:
    db_path = Path(db_path or get_default_db_path())
    output_dir = Path(output_dir)
    embeddings_path = output_dir / "embeddings_cache.npz"
    topics_path = output_dir / "openalex_topics_cache.json"

    print("=" * 60)
    print("Cluster-Based Performance Analysis")
    print("=" * 60)

    # Load data
    print("\nLoading embeddings...")
    embeddings, sample_ids = load_embeddings(embeddings_path, db_path)
    print(f"  Loaded {len(sample_ids)} embeddings")

    print("\nLoading OpenAlex topics...")
    topics = load_openalex_topics(topics_path)
    print(f"  Loaded topics for {len(topics)} papers")

    print("\nLoading F1 scores from database...")
    scores_df = load_f1_scores(db_path, judge_model=judge_model, task_type=task_type)
    print(f"  Loaded {len(scores_df)} evaluation records")

    sample_f1 = compute_sample_mean_f1(scores_df)
    print(f"  Mean F1 computed for {len(sample_f1)} samples")

    # Find optimal k
    print("\nFinding optimal k for k-means...")
    optimal_k, silhouette_results = find_optimal_k(embeddings)
    print(f"  Optimal k: {optimal_k}")

    # K-means clustering
    print(f"\nRunning k-means with k={optimal_k}...")
    kmeans_labels = cluster_kmeans(embeddings, optimal_k)

    kmeans_stats = compute_cluster_stats(kmeans_labels, sample_ids, sample_f1)
    kmeans_info = characterize_clusters(kmeans_labels, sample_ids, topics)
    kmeans_tests = run_statistical_tests(kmeans_labels, sample_ids, sample_f1)

    print("\nK-means cluster summary:")
    for _, row in kmeans_stats.iterrows():
        info = kmeans_info[row['cluster']]
        print(f"  Cluster {row['cluster']} ({info['label']}): n={row['n_samples']}, F1={row['mean_f1']:.3f} +/- {row['std_f1']:.3f}")

    # HDBSCAN clustering
    hdbscan_labels = None
    hdbscan_stats = None
    hdbscan_info = None
    hdbscan_tests = None

    if HAS_HDBSCAN:
        print("\nRunning HDBSCAN...")
        hdbscan_labels = cluster_hdbscan(embeddings)
        n_clusters = len(set(hdbscan_labels)) - (1 if -1 in hdbscan_labels else 0)
        n_noise = (hdbscan_labels == -1).sum()
        print(f"  Found {n_clusters} clusters, {n_noise} noise points")

        if n_clusters >= 2:
            hdbscan_stats = compute_cluster_stats(hdbscan_labels, sample_ids, sample_f1)
            hdbscan_info = characterize_clusters(hdbscan_labels, sample_ids, topics)
            hdbscan_tests = run_statistical_tests(hdbscan_labels, sample_ids, sample_f1)

    # Generate outputs
    print("\nGenerating outputs...")

    plot_f1_by_cluster(
        kmeans_stats, kmeans_info,
        output_dir / 'cluster_performance.png',
        title=f"F1 Score by Embedding Cluster (k={optimal_k})"
    )

    plot_cluster_umap(
        embeddings, kmeans_labels, kmeans_info,
        output_dir / 'cluster_umap.png'
    )

    generate_report(
        kmeans_stats, kmeans_info, kmeans_tests,
        hdbscan_stats, hdbscan_info, hdbscan_tests,
        silhouette_results, optimal_k,
        output_dir / 'cluster_analysis.md'
    )

    # Print statistical test results
    print("\n" + "=" * 60)
    print("Statistical Tests (K-Means)")
    print("=" * 60)
    if 'error' not in kmeans_tests:
        print(f"ANOVA: F={kmeans_tests['anova_f']:.3f}, p={kmeans_tests['anova_p']:.4f}")
        print(f"Kruskal-Wallis: H={kmeans_tests['kruskal_h']:.3f}, p={kmeans_tests['kruskal_p']:.4f}")
        print(f"Effect size (eta-squared): {kmeans_tests['eta_squared']:.4f}")
    else:
        print(f"Error: {kmeans_tests['error']}")

    print("\nDone!")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Analyze cluster performance from cached embeddings")
    parser.add_argument("--db", default=get_default_db_path(), help="SQLite DB path")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory")
    parser.add_argument(
        "--judge-model",
        default=get_default_judge_model(),
        help=f"Fine-grained judge model (default: {get_default_judge_model()})",
    )
    parser.add_argument("--task-type", default="causal_graph_generation", help="Task type to analyze")
    args = parser.parse_args()

    run_cluster_performance_analysis(
        db_path=args.db,
        output_dir=args.out_dir,
        judge_model=args.judge_model,
        task_type=args.task_type,
    )


if __name__ == "__main__":
    main()
