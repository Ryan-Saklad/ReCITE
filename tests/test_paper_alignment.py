"""Paper statistics and hand-calculated scores for released responses."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from recite import dataset, get_paper_results, helpers, load_dataset

FIXTURES = Path(__file__).parent / "fixtures" / "acl2026"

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


def test_paper_fine_grained_results_match(monkeypatch: pytest.MonkeyPatch) -> None:
    # Only replace I/O. Run the released labels through the parser, scorer and aggregation.
    evaluations = []
    for model, response_id, evaluation_id in [
        ("deepseek/deepseek-r1", 2198, 30249),
        ("anthropic/claude-opus-4.5", 3507, 31099),
    ]:
        answer = (FIXTURES / f"evaluation-{evaluation_id}.yaml").read_text(encoding="utf-8")
        evaluations.append(
            dataset.Evaluation(
                id=evaluation_id,
                response_id=response_id,
                sample_id=90,
                model=model,
                task_type="causal_graph_generation",
                evaluator_type="fine_grained_deepseek/deepseek-v3.2",
                evaluation_answer=answer,
                score=0.0,
                evaluation_reasoning="",
                evaluation_date="",
            )
        )

    monkeypatch.setattr(dataset, "load_evaluations", lambda repo: evaluations)
    results = get_paper_results("fine_grained", repo="fixture")
    # Sample 90 has five nodes and six reference edges. See the fixture README for
    # the independent arithmetic. The research scorer includes one reversal for R1.
    expected = {
        "deepseek/deepseek-r1": (1, 5 / 9, 7 / 10, 17 / 72, 2567 / 4876, 9, 1),
        "anthropic/claude-opus-4.5": (29 / 30, 1 / 2, 23 / 30, 2 / 3, 26 / 37, 2, 0),
    }
    assert results.keys() == expected.keys()
    for model, (np_, nr, ep, er, f1, shd, reversals) in expected.items():
        metrics = results[model]
        assert metrics["n"] == 1
        for key, value in {
            "node_precision": np_,
            "node_recall": nr,
            "edge_precision": ep,
            "edge_recall": er,
            "f1": f1,
            "shd": shd,
            "normalized_shd": shd / 20,
            "shd_reversals": reversals,
        }.items():
            assert metrics[key]["mean"] == pytest.approx(value), (model, key)


def _check_named_response(monkeypatch: pytest.MonkeyPatch) -> None:
    # Only the fields consumed by the deterministic results path are needed.
    example = json.loads((FIXTURES / "named.json").read_text(encoding="utf-8"))
    sample = SimpleNamespace(**example["reference"])
    response = SimpleNamespace(**example["response"], response_answer="")
    monkeypatch.setattr(dataset, "load_dataset", lambda repo: [sample])
    monkeypatch.setattr(dataset, "load_responses", lambda repo: [response])
    results = get_paper_results(
        "deterministic", "causal_graph_generation_with_node_names", repo="fixture"
    )
    metrics = results["anthropic/claude-opus-4.5"]
    # Six edges per graph, five shared, five nodes. The historic PR curve has
    # points (6/25, 1), (5/6, 5/6), (1, 0) in (precision, recall) order.
    assert metrics["n"] == 1
    assert metrics["edge_precision"]["mean"] == pytest.approx(64 / 75)
    assert metrics["edge_recall"]["mean"] == pytest.approx(293 / 450)
    assert metrics["f1"]["mean"] == pytest.approx(2 * 384 * 293 / (450 * 677))
    assert metrics["shd"]["mean"] == 2
    assert metrics["normalized_shd"]["mean"] == pytest.approx(2 / 20)


def test_paper_name_assisted_results_match(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise ReCITE in lightweight CI with a fixed curve at the external CDT boundary."""

    def precision_recall(reference: np.ndarray, prediction: np.ndarray) -> tuple:
        # One-based IDs in alphabetical order. Require the exact graphs before
        # returning the independently derived curve for this specific example.
        assert reference.shape == prediction.shape == (5, 5)
        assert (np.argwhere(reference) + 1).tolist() == [
            [1, 3],
            [1, 4],
            [2, 3],
            [2, 4],
            [4, 2],
            [5, 4],
        ]
        assert (np.argwhere(prediction) + 1).tolist() == [
            [1, 3],
            [1, 4],
            [2, 3],
            [4, 2],
            [4, 5],
            [5, 4],
        ]
        return 64 / 75, [(6 / 25, 1), (5 / 6, 5 / 6), (1, 0)]

    def shd(reference: np.ndarray, prediction: np.ndarray) -> int:
        return int(np.count_nonzero(reference != prediction))

    monkeypatch.setattr(helpers, "_get_cdt_metrics", lambda: (precision_recall, shd))
    _check_named_response(monkeypatch)


def test_named_response_with_cdt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the same example through the actual library in the research environment."""
    _check_named_response(monkeypatch)
