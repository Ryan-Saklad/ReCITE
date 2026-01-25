"""Fine-grained score distribution analysis."""

from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from recite.helpers import get_model_display_name, get_default_db_path, get_default_judge_model

try:
    from yaml import CSafeLoader as YAMLLoader
except ImportError:
    from yaml import SafeLoader as YAMLLoader


def run_fine_grained_score_distribution(
    db_path: str | Path | None = None,
    judge_model: str = get_default_judge_model(),
    task_type: str = "causal_graph_generation",
) -> dict[str, dict[str, Counter]]:
    """Analyze fine-grained score distributions by model.

    Returns:
        dict mapping model -> dimension -> Counter of labels
    """
    db_path = Path(db_path or get_default_db_path())
    conn = sqlite3.connect(db_path)

    rows = conn.execute(
        """
        SELECT r.model, e.evaluation_answer
        FROM benchmark_evaluations e
        JOIN benchmark_responses r ON e.response_id = r.id
        WHERE e.evaluator_type = ?
        AND e.evaluation_answer IS NOT NULL
        AND r.task_type = ?
        """,
        (f"fine_grained_{judge_model}", task_type),
    ).fetchall()
    conn.close()

    print(f"Processing {len(rows)} evaluations...")

    model_scores: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))

    for model, answer in rows:
        try:
            fg = yaml.load(answer, Loader=YAMLLoader)
            if not fg or "edge_precision_evaluations" not in fg:
                continue

            for edge_eval in fg.get("edge_precision_evaluations", []):
                ge = edge_eval.get("graph_evaluation", {})
                for dim in ["abstraction_label", "directionality_label", "presence_label"]:
                    val = ge.get(dim)
                    if val is not None:
                        model_scores[model][f"graph_{dim}"][val] += 1

                te = edge_eval.get("text_evaluation", {})
                for dim in ["abstraction_label", "inference_label", "presence_label"]:
                    val = te.get(dim)
                    if val is not None:
                        model_scores[model][f"text_{dim}"][val] += 1

        except Exception:
            continue

    print()
    print("=" * 80)
    print(f"FINE-GRAINED SCORE DISTRIBUTIONS BY MODEL ({judge_model})")
    print("=" * 80)

    all_dims: set[str] = set()
    for model in model_scores:
        all_dims.update(model_scores[model].keys())

    for dim in sorted(all_dims):
        print(f"\n## {dim}\n")

        all_labels = set()
        for model in model_scores:
            all_labels.update(model_scores[model][dim].keys())
        all_labels = sorted([label for label in all_labels if label is not None])

        print("| Model | " + " | ".join(all_labels) + " |")
        print("|" + "---|" * (len(all_labels) + 1))

        sorted_models = sorted(
            model_scores.keys(),
            key=lambda m: sum(model_scores[m][dim].values()),
            reverse=True,
        )

        for model in sorted_models:
            counts = model_scores[model][dim]
            total = sum(counts.values())
            if total == 0:
                continue

            row = [get_model_display_name(model)]
            for label in all_labels:
                pct = counts[label] / total * 100 if total > 0 else 0
                row.append(f"{pct:.1f}%")
            print("| " + " | ".join(row) + " |")

    return model_scores
