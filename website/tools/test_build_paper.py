"""Regression tests for the historical scoring path."""

import pytest
from build_paper import named_edges, table4


def test_reversal_is_two_edits() -> None:
    # Historical output for a single reversed pair. Its exact edge F1 would be zero.
    f1, edits, p, r = table4({("A", "B")}, {("B", "A")})
    assert edits == 2
    assert p == 0.125
    assert r == 0.375
    assert f1 == pytest.approx(0.1875)


def test_empty_prediction_keeps_curve_endpoints() -> None:
    f1, edits, p, r = table4({("A", "B")}, set())
    assert edits == 1
    assert p == 0.625
    assert r == 0.5625
    assert f1 == pytest.approx(2 * p * r / (p + r))


def test_scored_graph_uses_released_correction() -> None:
    response = {
        "response_answer": "[]",
        "corrected_answer": (
            '```json\n{"relationships":[{"source":1,"sink":2},'
            '{"source":1,"target":2},{"source":2,"sink":37}]}\n```'
        ),
    }
    assert named_edges(response, ["A", "B"]) == [("A", "B"), ("B", "37")]
