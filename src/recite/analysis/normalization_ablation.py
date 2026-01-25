#!/usr/bin/env python3
"""Ablation study: Compare model performance on normalized vs original paper text.

This script tests whether removing explicit graph references from papers
affects task difficulty (reviewer concern).

Hypothesis: If F1 jumps significantly on original text, it confirms that
explicit references make the task trivial (transcription not reasoning).
"""
import asyncio
import json
import random
import re
import sqlite3
from pathlib import Path

import requests
from bs4 import BeautifulSoup

import sys

# Force unbuffered output for real-time progress
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from difflib import SequenceMatcher

from recite.benchmark import generate_causal_graph, _extract_graph_from_text
from recite.helpers import (
    calculate_full_metrics,
    nodes_to_node_dict,
    get_default_db_path,
    get_default_ablation_model,
    get_default_output_dir,
)


def compute_text_similarity(text1: str, text2: str) -> dict:
    """Compute similarity metrics between two texts."""
    # Length comparison
    len1, len2 = len(text1), len(text2)

    # SequenceMatcher ratio (0-1, 1 = identical)
    # Use quick_ratio for speed on long texts
    matcher = SequenceMatcher(None, text1[:50000], text2[:50000])  # Truncate for speed
    similarity = matcher.quick_ratio()

    # Word overlap
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    word_overlap = len(words1 & words2) / max(len(words1 | words2), 1)

    return {
        "len_normalized": len1,
        "len_original": len2,
        "len_ratio": len1 / max(len2, 1),
        "seq_similarity": similarity,
        "word_overlap": word_overlap,
    }

DEFAULT_OUTPUT_DIR = Path(get_default_output_dir("normalization_ablation"))
DB_PATH = Path(get_default_db_path())
OUTPUT_DIR = DEFAULT_OUTPUT_DIR
PAPER_CACHE_PATH = OUTPUT_DIR / "paper_text_cache.json"

DEFAULT_MODEL = get_default_ablation_model()
MODEL = DEFAULT_MODEL  # Will be overridden by --model arg
TASK_TYPE = "causal_graph_generation_with_node_names"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}


def compute_metrics_from_answer(
    answer: str | None,
    gt_edges: list[dict],
    nodes_provided: bool = True,
) -> dict | None:
    """Compute metrics from a model answer using existing helpers.

    This follows the same pattern as get_full_model_metrics in helpers.py.
    """
    if not answer:
        return None

    # Get ground truth nodes
    gt_nodes = {
        node
        for edge in gt_edges
        for node in (edge["source"], edge.get("sink") or edge.get("target"))
    }

    # Build name_to_id mapping (same as in helpers.py)
    node_dict = nodes_to_node_dict(gt_nodes)
    name_to_id = {entry["name"]: entry["id"] for entry in node_dict["nodes"]}
    id_to_name = {entry["id"]: entry["name"] for entry in node_dict["nodes"]}

    # Use robust extraction (same as in benchmark.py)
    generated = _extract_graph_from_text(answer, nodes_provided=nodes_provided, name_to_id=name_to_id)

    if not generated:
        return None

    gen_edges = generated.get("relationships", [])

    # Convert IDs back to names for metric calculation (same pattern as helpers.py lines 569-575)
    gen_edges_named = []
    for rel in gen_edges:
        src = rel.get("source")
        sink = rel.get("sink")
        if isinstance(src, int):
            src = id_to_name.get(src, str(src))
        if isinstance(sink, int):
            sink = id_to_name.get(sink, str(sink))
        gen_edges_named.append({"source": src, "sink": sink})

    # Use the standard metrics function
    metrics = calculate_full_metrics(gt_edges, gen_edges_named)
    return metrics


def fetch_via_wayback(url: str, max_retries: int = 3) -> str | None:
    """Fetch a URL via the Wayback Machine (Internet Archive) with retry."""
    import time

    for attempt in range(max_retries):
        try:
            # First, check if Wayback has a snapshot
            check_url = f"https://archive.org/wayback/available?url={url}"
            resp = requests.get(check_url, timeout=15, headers=HEADERS)
            data = resp.json()

            snapshot = data.get("archived_snapshots", {}).get("closest", {})
            if not snapshot.get("available"):
                return None

            wayback_url = snapshot["url"]
            # Ensure HTTPS
            wayback_url = wayback_url.replace("http://web.archive.org", "https://web.archive.org")
            if attempt == 0:
                print(f"  Using Wayback: {wayback_url[:60]}...")

            resp = requests.get(wayback_url, timeout=30, headers=HEADERS)
            resp.raise_for_status()
            return resp.text

        except requests.exceptions.ConnectionError as e:
            if attempt < max_retries - 1:
                delay = 3 * (attempt + 1)  # 3s, 6s, 9s
                print(f"  Wayback rate limited, retrying in {delay}s...")
                time.sleep(delay)
            else:
                print(f"  Wayback error after {max_retries} attempts: {e}")
                return None
        except Exception as e:
            print(f"  Wayback error: {e}")
            return None
    return None


def extract_mdpi_text(html: str) -> str | None:
    """Extract text from MDPI HTML content."""
    soup = BeautifulSoup(html, "html.parser")

    # Remove Wayback Machine toolbar if present
    for el in soup.select("#wm-ipp-base, #wm-ipp"):
        el.decompose()

    body = soup.find("div", class_="html-body") or soup.find("article")
    if not body:
        return None

    # Remove unwanted sections
    for selector in ["div.html-references", "section.html-acknowledgments",
                     "div.html-author-notes", "div.html-abbreviations", "footer",
                     "script", "style", "nav"]:
        for el in body.select(selector):
            el.decompose()

    text = body.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def fetch_mdpi_paper(url: str) -> str | None:
    """Fetch and extract text from MDPI paper (with Wayback fallback)."""
    # Try direct fetch first
    try:
        resp = requests.get(url, timeout=30, headers=HEADERS)
        if resp.status_code == 200:
            text = extract_mdpi_text(resp.text)
            if text and len(text) > 1000:
                return text
    except Exception:
        pass

    # Fallback to Wayback Machine
    print(f"  Direct fetch failed, trying Wayback Machine...")
    html = fetch_via_wayback(url)
    if html:
        return extract_mdpi_text(html)

    return None


def fetch_plos_paper(doi: str) -> str | None:
    """Fetch and extract text from PLOS paper."""
    try:
        if "doi.org" in doi:
            doi = doi.replace("https://doi.org/", "").replace("http://doi.org/", "")
        url = f"https://journals.plos.org/plosone/article?id={doi}"
        resp = requests.get(url, timeout=30, headers=HEADERS)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        body = soup.find("div", class_="article-content") or soup.find("article")
        if not body:
            print(f"  Warning: Could not find article body")
            return None

        for selector in ["div.references", "section.acknowledgments", "div.author-info"]:
            for el in body.select(selector):
                el.decompose()

        text = body.get_text(separator="\n", strip=True)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text

    except Exception as e:
        print(f"  Error fetching PLOS paper {doi}: {e}")
        return None


def fetch_original_text(doi: str) -> str | None:
    """Fetch original paper text based on DOI/URL."""
    if "mdpi.com" in doi:
        return fetch_mdpi_paper(doi)
    elif "doi.org" in doi and "10.1371" in doi:
        return fetch_plos_paper(doi)
    elif doi.startswith("10.1371"):
        return fetch_plos_paper(doi)
    elif "doi.org" in doi:
        clean_doi = doi.replace("https://doi.org/", "").replace("http://doi.org/", "")
        return fetch_original_text(clean_doi)
    elif doi.startswith("10."):
        try:
            resp = requests.get(f"https://doi.org/{doi}", timeout=30, headers=HEADERS, allow_redirects=True)
            final_url = resp.url
            if "mdpi.com" in final_url:
                return fetch_mdpi_paper(final_url)
            elif "plos" in final_url:
                return fetch_plos_paper(doi)
            else:
                print(f"  Unknown publisher: {final_url}")
                return None
        except Exception as e:
            print(f"  Error resolving DOI: {e}")
            return None
    else:
        print(f"  Unknown DOI format: {doi}")
        return None


def get_existing_metrics(sample_ids: list[int]) -> dict[int, dict]:
    """Get existing evaluation results using same logic as helpers.py."""
    conn = sqlite3.connect(DB_PATH)
    results = {}

    for sample_id in sample_ids:
        row = conn.execute('''
            SELECT COALESCE(br.corrected_answer, br.response_answer), cg.corrected_json
            FROM benchmark_responses br
            JOIN causal_graphs cg ON br.sample_id = cg.sample_id
            WHERE br.sample_id = ? AND br.model = ? AND br.task_type = ?
        ''', (sample_id, MODEL, TASK_TYPE)).fetchone()

        if row:
            answer, gt_json = row
            gt_edges = json.loads(gt_json)
            metrics = compute_metrics_from_answer(answer, gt_edges, nodes_provided=True)
            if metrics:
                results[sample_id] = {
                    "f1": metrics["f1"],
                    "precision": metrics["edge_precision"],
                    "recall": metrics["edge_recall"],
                }

    conn.close()
    return results


def select_samples(n: int = 10, seed: int = 42, doi_filter: str | None = None) -> list[dict]:
    """Select samples for ablation."""
    conn = sqlite3.connect(DB_PATH)

    query = '''
        SELECT DISTINCT cg.sample_id, cg.doi, cg.title, cg.corrected_json
        FROM causal_graphs cg
        JOIN benchmark_responses r ON cg.sample_id = r.sample_id
        WHERE r.model = ? AND r.task_type = ?
    '''
    params = [MODEL, TASK_TYPE]

    if doi_filter:
        query += ' AND cg.doi LIKE ?'
        params.append(f'%{doi_filter}%')

    query += ' ORDER BY cg.sample_id'
    rows = conn.execute(query, params).fetchall()
    conn.close()

    samples = [
        {"sample_id": r[0], "doi": r[1], "title": r[2], "ground_truth": json.loads(r[3])}
        for r in rows
    ]

    random.seed(seed)
    return random.sample(samples, min(n, len(samples)))


async def run_ablation_single(sample: dict, original_text: str, timeout_seconds: int = 120) -> dict | None:
    """Run benchmark on original text for a single sample with timeout."""
    gt_edges = sample["ground_truth"]
    gt_nodes = {
        node for edge in gt_edges
        for node in (edge["source"], edge.get("sink") or edge.get("target"))
    }

    try:
        # Wrap API call with timeout
        answer, reasoning, finish_reason = await asyncio.wait_for(
            generate_causal_graph(
                original_text, gt_nodes, MODEL,
                provide_node_names=True,
            ),
            timeout=timeout_seconds
        )

        metrics = compute_metrics_from_answer(answer, gt_edges, nodes_provided=True)
        if metrics:
            return {
                "f1": metrics["f1"],
                "precision": metrics["edge_precision"],
                "recall": metrics["edge_recall"],
            }

    except asyncio.TimeoutError:
        print(f"  TIMEOUT after {timeout_seconds}s")
        return None
    except Exception as e:
        print(f"  Error: {e}")

    return None


def get_normalized_text(sample_id: int) -> str | None:
    """Get the normalized text from the database."""
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT input_text FROM causal_graphs WHERE sample_id = ?", (sample_id,)).fetchone()
    conn.close()
    return row[0] if row else None


async def run_ablation_with_fetch(
    sample: dict, existing: dict, semaphore: asyncio.Semaphore, timeout_seconds: int = 120
) -> dict | None:
    """Fetch original text and run ablation for a single sample (with semaphore)."""
    sid = sample["sample_id"]
    doi = sample["doi"]
    title = sample["title"][:50]

    # Check paper cache first
    original_text = get_cached_paper(sid)
    if original_text:
        print(f"[Sample {sid}] Using cached paper text ({len(original_text):,} chars)")
    else:
        print(f"[Sample {sid}] Fetching {title}...")
        original_text = fetch_original_text(doi)
        if not original_text:
            print(f"[Sample {sid}] SKIPPED: Could not fetch")
            return None
        # Cache the fetched text
        save_paper_to_cache(sid, original_text)
        print(f"[Sample {sid}] Fetched and cached {len(original_text):,} chars")

    # Get normalized text for comparison
    normalized_text = get_normalized_text(sid)
    text_sim = compute_text_similarity(normalized_text or "", original_text) if normalized_text else {}

    print(f"[Sample {sid}] Running inference (norm: {text_sim.get('len_normalized', 0):,} chars)...")

    async with semaphore:
        ablation = await run_ablation_single(sample, original_text, timeout_seconds)

    if ablation:
        ex = existing.get(sid, {})
        delta = ablation["f1"] - ex.get("f1", 0)
        result = {
            "sample_id": sid,
            "title": title,
            "f1_normalized": ex.get("f1", 0),
            "f1_original": ablation["f1"],
            "delta": delta,
            **text_sim,  # Include similarity metrics
        }
        print(
            f"[Sample {sid}] F1: {ex.get('f1', 0):.3f} -> {ablation['f1']:.3f} "
            f"(Delta={delta:+.3f}) | sim={text_sim.get('word_overlap', 0):.2f}"
        )
        return result
    else:
        print(f"[Sample {sid}] FAILED/TIMEOUT")
        return None


def load_cache(cache_path: Path) -> dict[int, dict]:
    """Load cached results from JSON file."""
    if cache_path.exists():
        with open(cache_path) as f:
            data = json.load(f)
            # Convert string keys back to ints
            return {int(k): v for k, v in data.items()}
    return {}


def save_cache(cache_path: Path, results: dict[int, dict]):
    """Save results to cache file (atomic write)."""
    tmp_path = cache_path.with_suffix(".tmp")
    with open(tmp_path, "w") as f:
        json.dump(results, f, indent=2)
    tmp_path.rename(cache_path)


# Global paper text cache
_paper_cache: dict[int, str] = {}
_paper_cache_loaded = False


def configure_paths(db_path: Path, output_dir: Path) -> None:
    """Configure global paths for DB and output/cache locations."""
    global DB_PATH, OUTPUT_DIR, PAPER_CACHE_PATH, _paper_cache_loaded
    DB_PATH = Path(db_path)
    OUTPUT_DIR = Path(output_dir)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_CACHE_PATH = OUTPUT_DIR / "paper_text_cache.json"
    _paper_cache_loaded = False


def load_paper_cache() -> dict[int, str]:
    """Load cached paper texts from JSON file."""
    global _paper_cache, _paper_cache_loaded
    if not _paper_cache_loaded:
        if PAPER_CACHE_PATH.exists():
            with open(PAPER_CACHE_PATH) as f:
                data = json.load(f)
                _paper_cache = {int(k): v for k, v in data.items()}
            print(f"Loaded {len(_paper_cache)} cached paper texts")
        _paper_cache_loaded = True
    return _paper_cache


def save_paper_to_cache(sample_id: int, text: str):
    """Save a paper text to cache (thread-safe atomic write)."""
    global _paper_cache
    _paper_cache[sample_id] = text
    tmp_path = PAPER_CACHE_PATH.with_suffix(".tmp")
    with open(tmp_path, "w") as f:
        json.dump(_paper_cache, f)
    tmp_path.rename(PAPER_CACHE_PATH)


def get_cached_paper(sample_id: int) -> str | None:
    """Get paper text from cache if available."""
    cache = load_paper_cache()
    return cache.get(sample_id)


def get_all_samples(doi_filter: str | None = None) -> list[dict]:
    """Get ALL samples that have benchmark results (not random subset)."""
    conn = sqlite3.connect(DB_PATH)

    query = '''
        SELECT DISTINCT cg.sample_id, cg.doi, cg.title, cg.corrected_json
        FROM causal_graphs cg
        JOIN benchmark_responses r ON cg.sample_id = r.sample_id
        WHERE r.model = ? AND r.task_type = ?
    '''
    params = [MODEL, TASK_TYPE]

    if doi_filter:
        query += ' AND cg.doi LIKE ?'
        params.append(f'%{doi_filter}%')

    query += ' ORDER BY cg.sample_id'
    rows = conn.execute(query, params).fetchall()
    conn.close()

    return [
        {"sample_id": r[0], "doi": r[1], "title": r[2], "ground_truth": json.loads(r[3])}
        for r in rows
    ]


async def run_ablation_with_cache(
    sample: dict,
    existing: dict,
    cache: dict[int, dict],
    cache_path: Path,
    cache_lock: asyncio.Lock,
    semaphore: asyncio.Semaphore,
    timeout_seconds: int = 300,
) -> dict | None:
    """Fetch original text and run ablation, with caching."""
    sid = sample["sample_id"]

    # Skip if already in cache
    if sid in cache:
        print(f"[Sample {sid}] CACHED: F1={cache[sid].get('f1_original', 0):.3f}")
        return cache[sid]

    # Run the ablation
    result = await run_ablation_with_fetch(sample, existing, semaphore, timeout_seconds)

    # Save to cache immediately (thread-safe)
    if result:
        async with cache_lock:
            cache[sid] = result
            save_cache(cache_path, cache)

    return result


async def _run_normalization_ablation(args) -> None:
    import numpy as np

    configure_paths(Path(args.db), Path(args.out_dir))

    # Set global MODEL from args
    global MODEL
    MODEL = args.model

    # Setup cache
    cache_path = OUTPUT_DIR / f"{args.task_name}_cache.json"
    report_path = OUTPUT_DIR / f"{args.task_name}.md"

    print("=" * 60)
    print("Normalization Ablation Study")
    print("=" * 60)
    print(f"Model: {MODEL}")
    print(f"Task name: {args.task_name}")
    print(f"Cache: {cache_path}")
    print(f"Max concurrent: {args.concurrent}")
    print(f"Timeout: {args.timeout}s")

    # Load existing cache
    cache = load_cache(cache_path)
    if cache:
        print(f"Loaded {len(cache)} cached results")

    # Select samples
    if args.samples:
        sample_ids = [int(x) for x in args.samples.split(",")]
        conn = sqlite3.connect(DB_PATH)
        samples = []
        for sid in sample_ids:
            row = conn.execute(
                "SELECT sample_id, doi, title, corrected_json FROM causal_graphs WHERE sample_id = ?",
                (sid,)
            ).fetchone()
            if row:
                samples.append({
                    "sample_id": row[0], "doi": row[1], "title": row[2],
                    "ground_truth": json.loads(row[3]),
                })
        conn.close()
    elif args.all:
        doi_filter = "10.1371" if args.plos_only else None
        samples = get_all_samples(doi_filter)
    else:
        doi_filter = "10.1371" if args.plos_only else None
        samples = select_samples(args.n, args.seed, doi_filter)

    # Load paper cache
    paper_cache = load_paper_cache()

    # Fetch-only mode: just cache papers without running inference
    if args.fetch_only:
        import time
        papers_to_fetch = [s for s in samples if s["sample_id"] not in paper_cache]
        print(f"\nFetch-only mode: {len(papers_to_fetch)} papers to fetch ({len(paper_cache)} already cached)")

        for i, sample in enumerate(papers_to_fetch, 1):
            sid = sample["sample_id"]
            doi = sample["doi"]
            title = sample["title"][:50]

            print(f"[{i}/{len(papers_to_fetch)}] Sample {sid}: {title}...")
            text = fetch_original_text(doi)
            if text:
                save_paper_to_cache(sid, text)
                print(f"  Cached {len(text):,} chars")
            else:
                print(f"  FAILED")

            # Rate limit for Wayback Machine (2s between requests)
            if i < len(papers_to_fetch):
                time.sleep(2)

        print(f"\nDone. Total papers cached: {len(load_paper_cache())}")
        return

    # Count how many need to be run
    pending_samples = [s for s in samples if s["sample_id"] not in cache]
    print(f"\nTotal samples: {len(samples)}")
    print(f"Already cached: {len(samples) - len(pending_samples)}")
    print(f"To run: {len(pending_samples)}")

    # Get existing baseline results
    sample_ids = [s["sample_id"] for s in samples]
    existing = get_existing_metrics(sample_ids)
    print(f"Found existing baseline results for {len(existing)} samples")

    if not pending_samples:
        print("\nAll samples already cached, skipping inference...")
        results = list(cache.values())
    else:
        # Run ablation in parallel with caching
        print(f"\nRunning {len(pending_samples)} samples in parallel (timeout={args.timeout}s)...")
        semaphore = asyncio.Semaphore(args.concurrent)
        cache_lock = asyncio.Lock()

        tasks = [
            run_ablation_with_cache(s, existing, cache, cache_path, cache_lock, semaphore, args.timeout)
            for s in samples  # Run all, cached ones will be skipped
        ]
        all_results = await asyncio.gather(*tasks)

        # Filter out None results
        results = [r for r in all_results if r is not None]

    # Summary
    if results:
        print("\n" + "=" * 60)
        print("RESULTS")
        print("=" * 60)

        f1_norm = [r["f1_normalized"] for r in results]
        f1_orig = [r["f1_original"] for r in results]
        deltas = [r["delta"] for r in results]

        print(f"\nSamples: {len(results)}")
        print(f"Mean F1 (normalized): {np.mean(f1_norm):.3f} +/- {np.std(f1_norm):.3f}")
        print(f"Mean F1 (original):   {np.mean(f1_orig):.3f} +/- {np.std(f1_orig):.3f}")
        print(f"Mean Delta:           {np.mean(deltas):+.3f}")

        # Write report
        with open(report_path, "w") as f:
            f.write("# Normalization Ablation Study\n\n")
            f.write(f"**Task**: {args.task_name}\n")
            f.write(f"**Model**: {MODEL}\n")
            f.write(f"**Samples**: {len(results)}\n\n")
            f.write("## Summary\n\n")
            f.write(f"- Mean F1 (normalized): {np.mean(f1_norm):.3f} +/- {np.std(f1_norm):.3f}\n")
            f.write(f"- Mean F1 (original): {np.mean(f1_orig):.3f} +/- {np.std(f1_orig):.3f}\n")
            f.write(f"- Mean Delta: {np.mean(deltas):+.3f}\n\n")
            f.write("## Per-Sample Results\n\n")
            f.write("| Sample | F1 Norm | F1 Orig | Delta |\n")
            f.write("|--------|---------|---------|---|\n")
            for r in sorted(results, key=lambda x: x["delta"], reverse=True):
                f.write(f"| {r['sample_id']} | {r['f1_normalized']:.3f} | {r['f1_original']:.3f} | {r['delta']:+.3f} |\n")

        print(f"\nReport: {report_path}")
        print(f"Cache: {cache_path}")


def run_normalization_ablation(
    db_path: str | Path | None = None,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    n: int = 10,
    run_all: bool = False,
    seed: int = 42,
    samples: str | None = None,
    plos_only: bool = False,
    concurrent: int = 5,
    timeout: int = 300,
    task_name: str = "normalization_ablation_full",
    fetch_only: bool = False,
    model: str = DEFAULT_MODEL,
) -> None:
    """Run the normalization ablation study."""
    class _Args:
        pass

    args = _Args()
    args.db = str(db_path or get_default_db_path())
    args.out_dir = str(output_dir)
    args.n = n
    args.all = run_all
    args.seed = seed
    args.samples = samples
    args.plos_only = plos_only
    args.concurrent = concurrent
    args.timeout = timeout
    args.task_name = task_name
    args.fetch_only = fetch_only
    args.model = model

    asyncio.run(_run_normalization_ablation(args))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run normalization ablation study")
    parser.add_argument("--db", default=get_default_db_path(), help="SQLite DB path")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory")
    parser.add_argument("-n", type=int, default=10, help="Number of samples (ignored if --all)")
    parser.add_argument("--all", action="store_true", help="Run on ALL samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--samples", type=str, help="Comma-separated sample IDs")
    parser.add_argument("--plos-only", action="store_true", help="Only use PLOS papers (more reliable fetching)")
    parser.add_argument("--concurrent", type=int, default=5, help="Max concurrent API calls")
    parser.add_argument("--timeout", type=int, default=300, help="Timeout per API call in seconds")
    parser.add_argument(
        "--task-name",
        type=str,
        default="normalization_ablation_full",
        help="Unique task name for caching (avoid mixing with other runs)",
    )
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="Only fetch and cache papers, don't run inference",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Model to use (default: {DEFAULT_MODEL})",
    )
    args = parser.parse_args()

    asyncio.run(_run_normalization_ablation(args))


if __name__ == "__main__":
    main()
