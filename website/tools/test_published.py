"""Compare Explorer aggregates with the benchmark's published reference values."""

import json
from pathlib import Path
from statistics import fmean, pstdev

from build_paper import MODELS

from recite.published_results import PUBLISHED_FINE_GRAINED, PUBLISHED_NAME_ASSISTED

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
    assert MODELS.keys() == PUBLISHED_FINE_GRAINED.keys() == PUBLISHED_NAME_ASSISTED.keys()

    for model, key in MODELS.items():
        index = keys.index(key)
        scores = [row["m"][index] for row in data["samples"] if row["m"][index] is not None]
        for metric, column in STANDARD.items():
            values = [record[column] for record in scores]
            digits = 1 if metric == "shd" else 3
            actual = round(fmean(values), digits), round(pstdev(values), digits)
            assert actual == PUBLISHED_FINE_GRAINED[model][metric], (model, metric)

        for metric, column in NAMED.items():
            values = [record[column] for record in scores if record[column] is not None]
            actual_mean = round(fmean(values), 1 if metric == "shd" else 3)
            assert actual_mean == PUBLISHED_NAME_ASSISTED[model][metric], (model, metric)
