#!/usr/bin/env python3
"""Analyze textual and domain diversity of ReCITE benchmark papers.

This script:
1. Looks up papers in OpenAlex to get topic/domain classifications
2. Computes Shannon entropy and effective number of domains
3. Embeds paper abstracts using a transformer model
4. Samples reference papers from OpenAlex for comparison
5. Creates UMAP visualizations and computes diversity metrics

Output: Figures and summary statistics in RECITE_OUTPUT_DIR/diversity
"""

import json
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

import numpy as np
import requests
from scipy.spatial.distance import cdist
from sklearn.metrics.pairwise import cosine_similarity

from recite.helpers import (
    get_default_db_path,
    get_default_judge_model,
    get_default_output_dir,
)

# Rate limiting for OpenAlex API
OPENALEX_DELAY = 0.1  # 10 requests/second is polite
OPENALEX_EMAIL = "recite-benchmark@example.com"  # For polite pool

# Output directory
OUTPUT_DIR = Path(get_default_output_dir("diversity"))


def get_openalex_headers():
    """Get headers for OpenAlex API requests."""
    return {
        "User-Agent": f"ReCITE-Benchmark/1.0 (mailto:{OPENALEX_EMAIL})",
        "Accept": "application/json",
    }


def reconstruct_abstract(inverted_index: dict) -> str:
    """Reconstruct abstract text from OpenAlex inverted index format."""
    if not inverted_index:
        return ""

    # inverted_index is {word: [positions]}
    words = []
    for word, positions in inverted_index.items():
        for pos in positions:
            words.append((pos, word))

    words.sort(key=lambda x: x[0])
    return " ".join(w[1] for w in words)


def lookup_paper_openalex(doi: str, title: str = None) -> dict | None:
    """Look up a paper in OpenAlex by DOI or title."""
    headers = get_openalex_headers()

    # Try DOI first (only if it looks like a DOI, not a URL)
    if doi and ("10." in doi or "doi.org" in doi):
        # Clean DOI - extract just the DOI part
        doi_clean = doi.replace("https://doi.org/", "").replace("http://doi.org/", "")

        # Only try if it starts with 10. (valid DOI prefix)
        if doi_clean.startswith("10."):
            url = f"https://api.openalex.org/works/doi:{doi_clean}"

            try:
                resp = requests.get(url, headers=headers, timeout=30)
                if resp.status_code == 200:
                    return resp.json()
            except Exception:
                pass

    # Fall back to title search (handles MDPI URLs and other non-standard DOIs)
    if title:
        url = "https://api.openalex.org/works"
        params = {"search": title[:200], "per_page": 1}  # Truncate long titles

        try:
            resp = requests.get(url, headers=headers, params=params, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("results"):
                    return data["results"][0]
        except Exception:
            pass

    return None


def extract_topics(work: dict) -> dict:
    """Extract topic hierarchy from OpenAlex work."""
    result = {
        "primary_topic": None,
        "primary_domain": None,
        "primary_field": None,
        "primary_subfield": None,
        "all_topics": [],
        "all_domains": [],
        "all_fields": [],
    }

    if not work:
        return result

    # Primary topic
    primary = work.get("primary_topic")
    if primary:
        result["primary_topic"] = primary.get("display_name")
        if primary.get("domain"):
            result["primary_domain"] = primary["domain"].get("display_name")
        if primary.get("field"):
            result["primary_field"] = primary["field"].get("display_name")
        if primary.get("subfield"):
            result["primary_subfield"] = primary["subfield"].get("display_name")

    # All topics
    topics = work.get("topics", [])
    for t in topics:
        if t.get("display_name"):
            result["all_topics"].append(t["display_name"])
        if t.get("domain", {}).get("display_name"):
            result["all_domains"].append(t["domain"]["display_name"])
        if t.get("field", {}).get("display_name"):
            result["all_fields"].append(t["field"]["display_name"])

    return result


def compute_shannon_entropy(counts: Counter) -> float:
    """Compute Shannon entropy from a counter of categories."""
    total = sum(counts.values())
    if total == 0:
        return 0.0

    probs = [c / total for c in counts.values()]
    entropy = -sum(p * np.log(p) for p in probs if p > 0)
    return entropy


def compute_effective_number(entropy: float) -> float:
    """Compute effective number of categories from entropy."""
    return np.exp(entropy)


def extract_abstract_from_text(input_text: str) -> str:
    """Extract abstract from the input_text markdown format."""
    # Look for ## Abstract section
    match = re.search(r'## Abstract\s*\n+(.+?)(?=\n## |\Z)', input_text, re.DOTALL)
    if match:
        abstract = match.group(1).strip()
        # Clean up - remove extra whitespace
        abstract = re.sub(r'\s+', ' ', abstract)
        return abstract

    # Fallback: return first ~500 words after title
    lines = input_text.split('\n')
    text_lines = [l for l in lines if not l.startswith('#') and l.strip()]
    return ' '.join(text_lines)[:2000]


def sample_openalex_papers(domain_filter: str, n_papers: int, exclude_dois: set) -> list[dict]:
    """Sample papers from OpenAlex for a given domain using search queries."""
    headers = get_openalex_headers()
    papers = []

    # Use search terms that work well with OpenAlex
    domain_search_terms = {
        "biology": "biology genetics molecular cell organism evolution",
        "physics": "physics quantum particle thermodynamics mechanics relativity",
        "computer science": "algorithm computer software machine learning neural network programming",
        "medicine": "clinical patient treatment therapy diagnosis medical hospital",
        "environmental science": "environmental ecology climate pollution sustainability",
        "engineering": "engineering systems mechanical electrical civil industrial",
        "business": "business management finance marketing organization",
        "chemistry": "chemistry chemical reaction synthesis materials",
    }

    search_terms = domain_search_terms.get(domain_filter, domain_filter)

    # Paginate through results with randomized starting page
    per_page = 100
    start_page = np.random.randint(1, 50)

    for page in range(start_page, start_page + 20):
        if len(papers) >= n_papers:
            break

        url = "https://api.openalex.org/works"
        params = {
            "search": search_terms,
            "filter": "has_abstract:true,type:article,publication_year:2018-2024",
            "per_page": per_page,
            "page": page,
        }

        try:
            resp = requests.get(url, headers=headers, params=params, timeout=30)
            time.sleep(OPENALEX_DELAY)

            if resp.status_code == 200:
                data = resp.json()
                for work in data.get("results", []):
                    doi = work.get("doi", "")
                    if doi and doi not in exclude_dois:
                        abstract = reconstruct_abstract(work.get("abstract_inverted_index", {}))
                        if abstract and len(abstract) > 100:
                            pt = work.get("primary_topic") or {}
                            papers.append({
                                "doi": doi,
                                "title": work.get("title", ""),
                                "abstract": abstract,
                                "domain": domain_filter,
                                "primary_topic": pt.get("display_name", "") if pt else "",
                            })
                            if len(papers) >= n_papers:
                                break
        except Exception as e:
            print(f"  Error sampling {domain_filter}: {e}")
            continue

    return papers[:n_papers]


def embed_texts(texts: list[str], model_name: str = "Alibaba-NLP/gte-large-en-v1.5") -> np.ndarray:
    """Embed texts using sentence-transformers."""
    from sentence_transformers import SentenceTransformer

    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name, trust_remote_code=True)

    # Truncate texts to avoid memory issues (model max is 8192 tokens, ~6000 words)
    # But we'll be conservative and truncate to ~2000 chars
    truncated_texts = [t[:2000] if len(t) > 2000 else t for t in texts]

    print(f"Embedding {len(truncated_texts)} texts...")
    # Use smaller batch size to avoid memory issues
    embeddings = model.encode(truncated_texts, show_progress_bar=True, batch_size=4)

    return np.array(embeddings)


def compute_mean_pairwise_cosine_distance(embeddings: np.ndarray) -> float:
    """Compute mean pairwise cosine distance within a set of embeddings."""
    if len(embeddings) < 2:
        return 0.0

    # Cosine similarity matrix
    sim_matrix = cosine_similarity(embeddings)

    # Get upper triangle (excluding diagonal)
    n = len(embeddings)
    upper_tri_indices = np.triu_indices(n, k=1)
    similarities = sim_matrix[upper_tri_indices]

    # Convert to distance
    distances = 1 - similarities
    return np.mean(distances)


def compute_mmd(X: np.ndarray, Y: np.ndarray, gamma: float = None) -> float:
    """Compute Maximum Mean Discrepancy between two distributions."""
    if gamma is None:
        # Use median heuristic
        XY = np.vstack([X, Y])
        dists = cdist(XY, XY, metric='euclidean')
        gamma = 1.0 / (2 * np.median(dists) ** 2)

    def rbf_kernel(A, B, gamma):
        dists = cdist(A, B, metric='sqeuclidean')
        return np.exp(-gamma * dists)

    K_XX = rbf_kernel(X, X, gamma)
    K_YY = rbf_kernel(Y, Y, gamma)
    K_XY = rbf_kernel(X, Y, gamma)

    m = len(X)
    n = len(Y)

    # Unbiased MMD estimator
    mmd = (np.sum(K_XX) - np.trace(K_XX)) / (m * (m - 1))
    mmd += (np.sum(K_YY) - np.trace(K_YY)) / (n * (n - 1))
    mmd -= 2 * np.mean(K_XY)

    return mmd


def create_umap_plot(
    recite_embeddings: np.ndarray,
    ref_embeddings: np.ndarray,
    ref_domains: list[str],
    output_path: Path,
):
    """Create UMAP scatter plot of ReCITE vs reference papers."""
    import matplotlib.pyplot as plt
    import umap

    print("Computing UMAP projection...")

    # Combine all embeddings
    all_embeddings = np.vstack([recite_embeddings, ref_embeddings])

    # Fit UMAP
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42)
    projected = reducer.fit_transform(all_embeddings)

    # Split back
    n_recite = len(recite_embeddings)
    recite_proj = projected[:n_recite]
    ref_proj = projected[n_recite:]

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))

    # Color map for reference domains
    domain_colors = {
        "biology": "#2ecc71",
        "physics": "#9b59b6",
        "computer science": "#e74c3c",
        "medicine": "#f39c12",
        "environmental science": "#16a085",
        "engineering": "#2980b9",
        "business": "#8e44ad",
        "chemistry": "#d35400",
    }

    # Plot reference papers by domain
    for domain in set(ref_domains):
        mask = [d == domain for d in ref_domains]
        indices = [i for i, m in enumerate(mask) if m]
        ax.scatter(
            ref_proj[indices, 0],
            ref_proj[indices, 1],
            c=domain_colors.get(domain, "#95a5a6"),
            label=f"Ref: {domain.capitalize()}",
            alpha=0.5,
            s=30,
        )

    # Plot ReCITE papers on top
    ax.scatter(
        recite_proj[:, 0],
        recite_proj[:, 1],
        c='black',
        label='ReCITE',
        alpha=0.8,
        s=50,
        edgecolors='white',
        linewidths=0.5,
    )

    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.set_title('ReCITE Papers vs Reference Papers (UMAP of Abstract Embeddings)')
    ax.legend(loc='best')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved UMAP plot to {output_path}")


def create_domain_distribution_plot(domain_counts: Counter, output_path: Path):
    """Create bar chart of domain distribution."""
    import matplotlib.pyplot as plt

    # Sort by count
    sorted_items = domain_counts.most_common()
    domains = [item[0] for item in sorted_items]
    counts = [item[1] for item in sorted_items]

    fig, ax = plt.subplots(figsize=(12, 6))

    bars = ax.barh(domains, counts, color='steelblue', edgecolor='black')
    ax.set_xlabel('Number of Papers')
    ax.set_ylabel('OpenAlex Domain')
    ax.set_title('Domain Distribution of ReCITE Papers (OpenAlex Topics)')

    # Add count labels
    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                str(count), va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved domain distribution plot to {output_path}")


def create_field_radar_chart(field_counts: Counter, output_path: Path, top_n: int = 10):
    """Create radar chart of field distribution."""
    import matplotlib.pyplot as plt
    import numpy as np

    # Get top N fields
    sorted_items = field_counts.most_common(top_n)
    fields = [item[0] for item in sorted_items]
    counts = [item[1] for item in sorted_items]
    total = sum(field_counts.values())
    percentages = [c / total for c in counts]

    # Shorten long field names
    field_labels = []
    for f in fields:
        if len(f) > 20:
            # Split at natural break points
            if "and" in f:
                parts = f.split(" and ")
                f = parts[0] + " &\n" + parts[1] if len(parts) > 1 else f
            elif "," in f:
                f = f.replace(", ", ",\n")
        field_labels.append(f)

    # Create radar chart
    num_vars = len(fields)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]
    percentages += percentages[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    # Plot
    ax.plot(angles, percentages, 'o-', linewidth=3, markersize=10, color='#2E86AB')
    ax.fill(angles, percentages, alpha=0.25, color='#2E86AB')

    # Customize
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(field_labels, size=11, fontweight='bold')
    ax.set_ylim(0, max(percentages) * 1.1)

    # Format y-axis as percentages
    yticks = ax.get_yticks()
    ax.set_yticklabels([f'{y*100:.0f}%' for y in yticks], size=10, fontweight='bold')

    ax.set_title('ReCITE Field Distribution\n(OpenAlex Topics)', size=16, fontweight='bold', y=1.08)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved field radar chart to {output_path}")


def create_f1_by_field_radar(
    db_path: Path,
    topic_data: dict,
    output_path: Path,
    judge_model: str = get_default_judge_model(),
    task_type: str = "causal_graph_generation_with_node_names",
    top_n_fields: int = 8,
    min_samples_per_model: int = 50,
):
    """Create radar chart of F1 performance by OpenAlex field for each model.

    Similar style to _generate_fine_grained_domain_radar in generate_paper_artifacts.py.
    """
    import matplotlib.pyplot as plt
    import re
    import yaml
    from collections import defaultdict

    from recite.dataset import _get_overall_scores
    from recite.helpers import get_model_display_name

    try:
        from yaml import CSafeLoader as YAMLLoader
    except ImportError:
        from yaml import SafeLoader as YAMLLoader

    # Build sample_id -> primary_field mapping
    # topic_data is keyed by sample_id (as string)
    sample_to_field = {}
    for sample_id_str, topics in topic_data.items():
        if topics.get("primary_field"):
            sample_to_field[int(sample_id_str)] = topics["primary_field"]

    # Get fine-grained evaluation scores
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT r.model, r.sample_id, e.evaluation_answer
        FROM benchmark_evaluations e
        JOIN benchmark_responses r ON e.response_id = r.id
        WHERE r.task_type = ?
        AND e.evaluator_type = ?
    ''', (task_type, f"fine_grained_{judge_model}"))
    rows = cursor.fetchall()
    conn.close()

    # Structure: {model: {field: [f1_scores]}}
    model_field_scores = defaultdict(lambda: defaultdict(list))

    for model, sample_id, answer in rows:
        if not answer or sample_id not in sample_to_field:
            continue

        field = sample_to_field[sample_id]

        try:
            match = re.search(r'```yaml\s*(.*?)\s*```', answer, re.DOTALL)
            if match:
                fg = yaml.load(match.group(1), Loader=YAMLLoader)
            else:
                fg = yaml.load(answer, Loader=YAMLLoader)

            if not fg:
                continue

            scores = _get_overall_scores(fg)
            f1 = scores["overall_f1"]
            model_field_scores[model][field].append(f1)
        except Exception:
            continue

    # Count samples per field across all models
    field_counts = Counter()
    for model_scores in model_field_scores.values():
        for field, scores in model_scores.items():
            field_counts[field] += len(scores)

    # Get top N fields by sample count
    top_fields = [f for f, _ in field_counts.most_common(top_n_fields)]

    # Filter models with enough samples
    models_to_plot = [
        m for m in model_field_scores.keys()
        if sum(len(v) for v in model_field_scores[m].values()) >= min_samples_per_model
    ]

    if not models_to_plot:
        print("No models with enough samples for F1 by field radar chart")
        return

    # Shorten field labels
    field_labels = []
    for f in top_fields:
        if len(f) > 20:
            if " and " in f:
                parts = f.split(" and ")
                f = parts[0] + " &\n" + parts[1]
            elif ", " in f:
                f = f.replace(", ", ",\n")
        field_labels.append(f)

    # Build data
    model_data = {}
    for model in models_to_plot:
        field_means = []
        for field in top_fields:
            scores = model_field_scores[model].get(field, [])
            field_means.append(np.mean(scores) if scores else 0)
        model_data[model] = field_means

    # Create radar chart
    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(polar=True))

    num_vars = len(top_fields)
    angles = [n / float(num_vars) * 2 * np.pi for n in range(num_vars)]
    angles += angles[:1]

    # Sort models by mean F1 (descending)
    sorted_models = sorted(model_data.items(), key=lambda x: np.mean(x[1]), reverse=True)

    # Colors
    tab10 = plt.cm.tab10.colors
    tab20 = plt.cm.tab20.colors
    colors = list(tab10) + [tab20[2], tab20[4], tab20[6], tab20[8]]

    for idx, (model, means) in enumerate(sorted_models):
        values = means + means[:1]
        ax.plot(angles, values, 'o-', linewidth=3, markersize=8,
                label=get_model_display_name(model), color=colors[idx % len(colors)], zorder=2)
        ax.fill(angles, values, alpha=0.08, color=colors[idx % len(colors)], zorder=1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(field_labels, size=14, fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], size=12, fontweight='bold')
    # Bring y-axis labels to front
    for label in ax.yaxis.get_ticklabels():
        label.set_zorder(100)
    ax.set_title('F1 Performance by OpenAlex Field', size=20, fontweight='bold', y=1.08)

    # Legend - positioned higher to avoid overlapping with labels
    legend = ax.legend(loc='upper left', bbox_to_anchor=(1.12, 1.0), ncol=1,
                       frameon=True, handlelength=1.0, markerscale=1.0, labelspacing=0.5,
                       borderpad=0.6, handletextpad=0.4)
    for text in legend.get_texts():
        text.set_fontsize(12)
        text.set_fontweight('bold')
    legend.get_frame().set_linewidth(1.5)

    plt.subplots_adjust(right=0.62)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved F1 by field radar chart to {output_path}")


def run_diversity_analysis(
    db_path: str | Path | None = None,
    output_dir: str | Path = OUTPUT_DIR,
    openalex_email: str | None = None,
    openalex_delay: float | None = None,
) -> None:
    """Run diversity analysis and save outputs to disk."""
    global OPENALEX_EMAIL, OPENALEX_DELAY, OUTPUT_DIR

    if openalex_email:
        OPENALEX_EMAIL = openalex_email
    if openalex_delay is not None:
        OPENALEX_DELAY = openalex_delay

    OUTPUT_DIR = Path(output_dir)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    db_path = Path(db_path or get_default_db_path())

    # Load papers from database
    print("Loading papers from database...")
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT sample_id, doi, title, input_text FROM causal_graphs ORDER BY sample_id"
    ).fetchall()
    conn.close()

    papers = []
    for sample_id, doi, title, input_text in rows:
        abstract = extract_abstract_from_text(input_text)
        papers.append({
            "sample_id": sample_id,
            "doi": doi,
            "title": title,
            "abstract": abstract,
        })

    print(f"Loaded {len(papers)} papers")

    # =========================================================================
    # Part 1: OpenAlex Topic Mapping
    # =========================================================================
    print("\n" + "="*60)
    print("Part 1: OpenAlex Topic Mapping")
    print("="*60)

    topic_cache_path = OUTPUT_DIR / "openalex_topics_cache.json"

    if topic_cache_path.exists():
        print("Loading cached OpenAlex topics...")
        with open(topic_cache_path) as f:
            topic_data = json.load(f)
    else:
        topic_data = {}
        print("Looking up papers in OpenAlex (this may take a few minutes)...")

        for i, paper in enumerate(papers):
            if i % 20 == 0:
                print(f"  Processing {i}/{len(papers)}...", flush=True)

            work = lookup_paper_openalex(paper["doi"], paper["title"])
            topics = extract_topics(work)
            topic_data[str(paper["sample_id"])] = topics

            time.sleep(OPENALEX_DELAY)

        # Cache results
        with open(topic_cache_path, 'w') as f:
            json.dump(topic_data, f, indent=2)
        print(f"Cached topic data to {topic_cache_path}")

    # Compute domain and field distributions
    primary_domains = Counter()
    primary_fields = Counter()
    all_domains = Counter()
    all_fields = Counter()

    found_count = 0
    for paper in papers:
        topics = topic_data.get(str(paper["sample_id"]), {})
        if topics.get("primary_domain"):
            found_count += 1
            primary_domains[topics["primary_domain"]] += 1
        if topics.get("primary_field"):
            primary_fields[topics["primary_field"]] += 1
        for d in topics.get("all_domains", []):
            all_domains[d] += 1
        for f in topics.get("all_fields", []):
            all_fields[f] += 1

    print(f"\nFound OpenAlex topics for {found_count}/{len(papers)} papers")

    # Compute entropy metrics
    domain_entropy = compute_shannon_entropy(primary_domains)
    field_entropy = compute_shannon_entropy(primary_fields)
    effective_domains = compute_effective_number(domain_entropy)
    effective_fields = compute_effective_number(field_entropy)

    print(f"\n## Domain-Level Statistics")
    print(f"  Unique primary domains: {len(primary_domains)}")
    print(f"  Shannon entropy: {domain_entropy:.3f}")
    print(f"  Effective number of domains: {effective_domains:.2f}")

    print(f"\n## Field-Level Statistics")
    print(f"  Unique primary fields: {len(primary_fields)}")
    print(f"  Shannon entropy: {field_entropy:.3f}")
    print(f"  Effective number of fields: {effective_fields:.2f}")

    print(f"\n## Primary Domain Distribution")
    for domain, count in primary_domains.most_common():
        pct = 100 * count / found_count
        print(f"  {domain}: {count} ({pct:.1f}%)")

    # Create domain distribution plot
    create_domain_distribution_plot(primary_domains, OUTPUT_DIR / "domain_distribution.png")

    # Create field radar chart
    create_field_radar_chart(primary_fields, OUTPUT_DIR / "field_radar.png")

    # Create F1 performance by field radar chart (using fine-grained v3.2 judge)
    create_f1_by_field_radar(
        db_path=db_path,
        topic_data=topic_data,
        output_path=OUTPUT_DIR / "f1_by_field_radar.png",
        judge_model=get_default_judge_model(),
        task_type="causal_graph_generation",
    )

    # =========================================================================
    # Part 2: Embedding Analysis
    # =========================================================================
    print("\n" + "="*60)
    print("Part 2: Embedding Analysis")
    print("="*60)

    embeddings_cache_path = OUTPUT_DIR / "embeddings_cache.npz"
    ref_papers_cache_path = OUTPUT_DIR / "reference_papers_cache.json"

    # Get ReCITE abstracts
    recite_abstracts = [p["abstract"] for p in papers]
    recite_dois = set(p["doi"] for p in papers)

    if embeddings_cache_path.exists() and ref_papers_cache_path.exists():
        print("Loading cached embeddings and reference papers...")
        cache = np.load(embeddings_cache_path)
        recite_embeddings = cache["recite_embeddings"]
        ref_embeddings = cache["ref_embeddings"]

        with open(ref_papers_cache_path) as f:
            ref_papers = json.load(f)
    else:
        # Sample reference papers from OpenAlex
        print("\nSampling reference papers from OpenAlex...")
        ref_papers = []

        ref_domains = [
            "environmental science",
            "engineering",
            "business",
            "medicine",
            "biology",
            "physics",
            "computer science",
            "chemistry",
        ]
        per_domain = 60
        for domain in ref_domains:
            print(f"  Sampling {domain} papers...")
            domain_papers = sample_openalex_papers(domain, per_domain, recite_dois)
            ref_papers.extend(domain_papers)
            print(f"    Got {len(domain_papers)} {domain} papers")

        print(f"\nTotal reference papers: {len(ref_papers)}")

        # Cache reference papers
        with open(ref_papers_cache_path, 'w') as f:
            json.dump(ref_papers, f, indent=2)

        # Embed all texts
        ref_abstracts = [p["abstract"] for p in ref_papers]
        all_texts = recite_abstracts + ref_abstracts

        all_embeddings = embed_texts(all_texts)

        recite_embeddings = all_embeddings[:len(recite_abstracts)]
        ref_embeddings = all_embeddings[len(recite_abstracts):]

        # Cache embeddings
        np.savez(
            embeddings_cache_path,
            recite_embeddings=recite_embeddings,
            ref_embeddings=ref_embeddings,
        )
        print(f"Cached embeddings to {embeddings_cache_path}")

    ref_domains = [p["domain"] for p in ref_papers]

    # =========================================================================
    # Part 3: Visualizations & Metrics
    # =========================================================================
    print("\n" + "="*60)
    print("Part 3: Visualizations & Metrics")
    print("="*60)

    # UMAP plot
    create_umap_plot(
        recite_embeddings,
        ref_embeddings,
        ref_domains,
        OUTPUT_DIR / "umap_diversity.png",
    )

    # Compute diversity metrics
    print("\n## Embedding Space Diversity Metrics")

    # Mean pairwise cosine distance within ReCITE
    recite_mpcd = compute_mean_pairwise_cosine_distance(recite_embeddings)
    print(f"  ReCITE mean pairwise cosine distance: {recite_mpcd:.4f}")

    ref_mpcd = compute_mean_pairwise_cosine_distance(ref_embeddings)
    print(f"  Reference mean pairwise cosine distance: {ref_mpcd:.4f}")

    # MMD analysis
    print("\n## Maximum Mean Discrepancy (MMD)")

    mmd_recite_reference = compute_mmd(recite_embeddings, ref_embeddings)
    print(f"  MMD(ReCITE, Reference): {mmd_recite_reference:.6f}")

    # =========================================================================
    # Save Summary Report
    # =========================================================================
    summary_path = OUTPUT_DIR / "diversity_summary.md"

    with open(summary_path, 'w') as f:
        f.write("# ReCITE Benchmark Diversity Analysis\n\n")

        f.write("## OpenAlex Topic Mapping\n\n")
        f.write(f"- Papers analyzed: {len(papers)}\n")
        f.write(f"- Papers found in OpenAlex: {found_count}\n\n")

        f.write("### Domain-Level Statistics\n\n")
        f.write(f"- Unique primary domains: {len(primary_domains)}\n")
        f.write(f"- Shannon entropy: {domain_entropy:.3f}\n")
        f.write(f"- Effective number of domains: {effective_domains:.2f}\n\n")

        f.write("### Field-Level Statistics\n\n")
        f.write(f"- Unique primary fields: {len(primary_fields)}\n")
        f.write(f"- Shannon entropy: {field_entropy:.3f}\n")
        f.write(f"- Effective number of fields: {effective_fields:.2f}\n\n")

        f.write("### Primary Domain Distribution\n\n")
        f.write("| Domain | Count | Percentage |\n")
        f.write("|--------|-------|------------|\n")
        for domain, count in primary_domains.most_common():
            pct = 100 * count / found_count if found_count > 0 else 0
            f.write(f"| {domain} | {count} | {pct:.1f}% |\n")

        f.write("\n## Embedding Analysis\n\n")
        f.write(f"- Embedding model: Alibaba-NLP/gte-large-en-v1.5\n")
        f.write(f"- ReCITE papers: {len(recite_embeddings)}\n")
        f.write(f"- Reference papers: {len(ref_embeddings)}\n\n")

        f.write("### Diversity Metrics\n\n")
        f.write(f"- ReCITE mean pairwise cosine distance: {recite_mpcd:.4f}\n")
        f.write(f"- Reference mean pairwise cosine distance: {ref_mpcd:.4f}\n")

        f.write("\n### Maximum Mean Discrepancy\n\n")
        f.write(f"- MMD(ReCITE, Reference): {mmd_recite_reference:.6f}\n")

        f.write("\n## Output Files\n\n")
        f.write("- `domain_distribution.png`: Bar chart of OpenAlex domain distribution\n")
        f.write("- `umap_diversity.png`: UMAP scatter plot of ReCITE vs reference papers\n")
        f.write("- `openalex_topics_cache.json`: Cached OpenAlex topic data\n")
        f.write("- `reference_papers_cache.json`: Cached reference paper data\n")
        f.write("- `embeddings_cache.npz`: Cached embeddings\n")

    print(f"\nSaved summary report to {summary_path}")
    print(f"\nDone! All outputs in {OUTPUT_DIR}/")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Analyze ReCITE diversity using OpenAlex")
    parser.add_argument("--db", default=get_default_db_path(), help="SQLite DB path")
    parser.add_argument("--out-dir", default=str(OUTPUT_DIR), help="Output directory")
    parser.add_argument("--openalex-email", default=OPENALEX_EMAIL, help="Email for OpenAlex polite pool")
    parser.add_argument("--openalex-delay", type=float, default=OPENALEX_DELAY, help="Delay between OpenAlex requests")
    args = parser.parse_args()

    run_diversity_analysis(
        db_path=args.db,
        output_dir=args.out_dir,
        openalex_email=args.openalex_email,
        openalex_delay=args.openalex_delay,
    )


if __name__ == "__main__":
    main()
