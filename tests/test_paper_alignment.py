"""Tests to ensure published values match computed results."""

from __future__ import annotations

import numpy as np

from recite import get_paper_results, load_dataset
from recite.published_results import PUBLISHED_FINE_GRAINED, PUBLISHED_NAME_ASSISTED


PAPER_DATASET_STATS = {
    "samples": 292,
    "text_length": {"min": 684, "max": 171141, "mean": 40541, "std": 17722},
    "nodes": {"min": 5, "max": 140, "mean": 25.0, "std": 15.8},
    "edges": {"min": 6, "max": 205, "mean": 37.4, "std": 24.3},
    "explicitness_mean": 0.877,
}


def _assert_rounded(actual: float, expected: float, decimals: int) -> None:
    assert round(actual, decimals) == round(expected, decimals)


def test_dataset_statistics_match_paper() -> None:
    dataset = load_dataset()
    text_lengths = [len(s.input_text) for s in dataset]
    node_counts = [s.num_nodes for s in dataset]
    edge_counts = [s.num_edges for s in dataset]
    # explicitness is evaluated as the proportion of nodes mentioned (explicit or implicit)

    assert len(dataset) == PAPER_DATASET_STATS["samples"]

    assert min(text_lengths) == PAPER_DATASET_STATS["text_length"]["min"]
    assert max(text_lengths) == PAPER_DATASET_STATS["text_length"]["max"]
    _assert_rounded(np.mean(text_lengths), PAPER_DATASET_STATS["text_length"]["mean"], 0)
    _assert_rounded(np.std(text_lengths, ddof=1), PAPER_DATASET_STATS["text_length"]["std"], 0)

    assert min(node_counts) == PAPER_DATASET_STATS["nodes"]["min"]
    assert max(node_counts) == PAPER_DATASET_STATS["nodes"]["max"]
    _assert_rounded(np.mean(node_counts), PAPER_DATASET_STATS["nodes"]["mean"], 1)
    _assert_rounded(np.std(node_counts, ddof=1), PAPER_DATASET_STATS["nodes"]["std"], 1)

    assert min(edge_counts) == PAPER_DATASET_STATS["edges"]["min"]
    assert max(edge_counts) == PAPER_DATASET_STATS["edges"]["max"]
    _assert_rounded(np.mean(edge_counts), PAPER_DATASET_STATS["edges"]["mean"], 1)
    _assert_rounded(np.std(edge_counts, ddof=1), PAPER_DATASET_STATS["edges"]["std"], 1)

    total_nodes = 0
    total_mentioned = 0
    for sample in dataset:
        values = list(sample.node_explicitness.values())
        total_nodes += len(values)
        total_mentioned += sum(1 for v in values if v in (1, 2))

    explicitness_overall = total_mentioned / total_nodes if total_nodes else 0.0
    _assert_rounded(explicitness_overall, PAPER_DATASET_STATS["explicitness_mean"], 3)


def test_paper_fine_grained_results_match() -> None:
    results = get_paper_results("fine_grained", "causal_graph_generation", repo="published")

    for model, expected in PUBLISHED_FINE_GRAINED.items():
        assert model in results, f"Missing model in results: {model}"
        metrics = results[model]

        for key, (mean_expected, std_expected) in expected.items():
            if key == "shd":
                _assert_rounded(metrics[key]["mean"], mean_expected, 1)
                _assert_rounded(metrics[key]["std"], std_expected, 1)
            elif key == "normalized_shd":
                _assert_rounded(metrics[key]["mean"], mean_expected, 3)
                _assert_rounded(metrics[key]["std"], std_expected, 3)
            else:
                _assert_rounded(metrics[key]["mean"], mean_expected, 3)
                _assert_rounded(metrics[key]["std"], std_expected, 3)


def test_paper_name_assisted_results_match() -> None:
    results = get_paper_results("deterministic", "causal_graph_generation_with_node_names", repo="published")

    for model, expected in PUBLISHED_NAME_ASSISTED.items():
        assert model in results, f"Missing model in results: {model}"
        metrics = results[model]

        _assert_rounded(metrics["edge_precision"]["mean"], expected["edge_precision"], 3)
        _assert_rounded(metrics["edge_recall"]["mean"], expected["edge_recall"], 3)
        _assert_rounded(metrics["f1"]["mean"], expected["f1"], 3)
        _assert_rounded(metrics["shd"]["mean"], expected["shd"], 1)
