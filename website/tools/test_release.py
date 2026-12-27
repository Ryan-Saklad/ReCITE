"""Offline checks of the ACL 2026 cohort and the two historical scoring paths."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import build_paper
import pytest
from verify_release import FIXTURES, MANIFEST

from recite.dataset import PAPER_JUDGE_MODEL
from recite.published_results import ARTICLE_COUNT, NAMED_COVERAGE, STANDARD_COVERAGE, Coverage

DATA = Path(__file__).resolve().parents[1] / "data"


def read_data(key: str, method: str) -> dict:
    text = (DATA / f"{key}.js").read_text(encoding="utf-8").strip()
    return json.loads(text.removeprefix(f"RECITE.{method}(").removesuffix(")"))


def test_release_sources() -> None:
    assert MANIFEST["sha256"] == {
        **{f"{key}.parquet": digest for key, digest in build_paper.HASHES.items()},
        "recite_project_page.zip": build_paper.ORIGINAL,
    }
    assert MANIFEST["models"] == {key: name for name, key in build_paper.MODELS.items()}
    assert MANIFEST["judges"][MANIFEST["primary_judge"]] == build_paper.PRIMARY
    assert build_paper.PRIMARY == f"fine_grained_{PAPER_JUDGE_MODEL}"
    assert MANIFEST["standard_task"] == "causal_graph_generation"
    assert MANIFEST["named_task"] == build_paper.NAMED
    for name, digest in MANIFEST["fixture_sha256"].items():
        # Git can translate newlines on checkout. Hash the original LF representation.
        data = (FIXTURES / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == digest, name


def test_release_membership() -> None:
    index = read_data("index", "index")
    models = [model["key"] for model in index["models"]]
    judges = [judge["key"] for judge in index["judges"]]
    assert set(models) == set(MANIFEST["models"])
    assert judges[0] == MANIFEST["primary_judge"]
    assert set(judges) == set(MANIFEST["judges"])
    samples = index["samples"]
    assert len(samples) == MANIFEST["samples"] == ARTICLE_COUNT == 292
    assert {r["id"] for r in samples} == set(range(1, 295)) - {63, 74}

    with (FIXTURES / MANIFEST["membership"]).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    pairs = {(int(r["sample_id"]), r["model"]): r for r in rows}
    assert len(pairs) == len(rows) == 2899
    assert pairs[90, "r1"]["standard"] == "2198"
    assert pairs[90, "r1"]["v3"] == "30249"
    assert pairs[90, "opus"]["standard"] == "3507"
    assert pairs[90, "opus"]["v3"] == "31099"
    assert pairs[143, "opus"]["named"] == "5084"
    counts = Counter(j for r in rows for j in judges if r[j])
    assert counts == MANIFEST["evaluations"]
    assert counts[judges[0]] == 2899 and sum(counts[j] for j in judges[1:]) == 1620
    assert sum(bool(r["named"]) for r in rows) == MANIFEST["named_responses"] == 2898

    for sample in samples:
        sid = sample["id"]
        graphs = read_data(f"s/{sid}", "sample")
        alternates = {(models[m], judges[j]) for m, j, *_ in sample["o"]}
        assert len(alternates) == len(sample["o"]), sid
        for key, scores in zip(models, sample["m"], strict=True):
            record = pairs.pop((sid, key), None)
            model = MANIFEST["models"][key]
            standard = STANDARD_COVERAGE.get(model, Coverage())
            named = NAMED_COVERAGE.get(model, Coverage())
            assert (sid in standard.missing) == (record is None)
            assert (sid in named.missing) == (record is None or not record["named"])
            assert (scores is not None) == (record is not None), (sid, key)
            if record is None:
                continue
            assert (sid in standard.empty) == (not graphs["m"][key]["e"])
            assert record["standard"] and record[judges[0]]
            for judge in judges[1:]:
                assert ((key, judge) in alternates) == bool(record[judge]), (sid, key, judge)
            graph = graphs["named"].get(key)
            assert (sid in named.empty) == (graph is not None and not graph["edges"])
            assert (scores[6] is not None) == bool(record["named"]), (sid, key)
            assert (str(graph["id"]) if graph else "") == record["named"], (sid, key)
    assert not pairs


def test_paper_shd_on_released_judgment() -> None:
    # Response 2198 has four extra edges, four missing edges and one reversal.
    text = (FIXTURES / "evaluation-30249.yaml").read_text(encoding="utf-8")
    scores = build_paper.table3(text)
    assert scores[0] == pytest.approx(2567 / 4876)
    assert scores[5] == 8
    assert scores[-1] == pytest.approx(8 / 20)


def test_paper_named_graph_on_released_response() -> None:
    example = json.loads((FIXTURES / "named.json").read_text(encoding="utf-8"))
    reference, response = example["reference"], example["response"]
    assert reference["id"] == response["sample_id"] == 143
    assert response["id"] == 5084
    gold = {(edge["source"], edge["target"]) for edge in reference["edges"]}
    predicted = set(build_paper.named_edges(response, sorted(reference["nodes"])))
    assert gold - predicted == {("Goods inventory", "Production running")}
    assert predicted - gold == {("Production running", "Productivity level")}
    f1, shd, precision, recall = build_paper.table4(gold, predicted)
    assert (precision, recall, f1, shd) == pytest.approx(
        (64 / 75, 293 / 450, 2 * 384 * 293 / (450 * 677), 2)
    )
