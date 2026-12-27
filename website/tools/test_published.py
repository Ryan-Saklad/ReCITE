"""Compare Explorer aggregates with the benchmark's published reference values."""

import json
from pathlib import Path
from statistics import fmean, pstdev

from build_paper import MODELS

from recite import get_paper_results

# Index slots used by the Explorer for the two experiments.
STANDARD = {
    "node_precision": 10,
    "node_recall": 11,
    "edge_precision": 12,
    "edge_recall": 13,
    "f1": 0,
    "shd": 5,
    "normalized_shd": 14,
}
NAMED = {"edge_precision": 15, "edge_recall": 16, "f1": 6, "shd": 7}


def test_explorer_matches_published_results() -> None:
    path = Path(__file__).resolve().parents[1] / "data" / "index.js"
    text = path.read_text(encoding="utf-8").strip()
    data = json.loads(text.removeprefix("RECITE.index(").removesuffix(")"))
    keys = [model["key"] for model in data["models"]]
    assert set(keys) == set(MODELS.values())
    standard = get_paper_results("fine_grained", repo="published")
    named = get_paper_results(
        "deterministic", "causal_graph_generation_with_node_names", repo="published"
    )
    assert MODELS.keys() == standard.keys() == named.keys()

    for model, key in MODELS.items():
        index = keys.index(key)
        scores = [row["m"][index] for row in data["samples"] if row["m"][index] is not None]
        assert standard[model]["n"] == len(scores)
        for metric, column in STANDARD.items():
            values = [record[column] for record in scores]
            digits = 1 if metric == "shd" else 3
            actual = round(fmean(values), digits), round(pstdev(values), digits)
            published = standard[model][metric]
            assert actual == (published["mean"], published["std"]), (model, metric)

        for metric, column in NAMED.items():
            values = [record[column] for record in scores if record[column] is not None]
            assert named[model]["n"] == len(values)
            assert named[model][metric]["std"] is None
            actual_mean = round(fmean(values), 1 if metric == "shd" else 3)
            assert actual_mean == named[model][metric]["mean"], (model, metric)
        assert named[model]["normalized_shd"] == {"mean": None, "std": None}
