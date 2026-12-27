"""Released answer counts and the distinction between missing and empty graphs."""

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from recite import cli, dataset, get_paper_results, helpers

QWEN = "qwen/qwen2.5-32b-instruct"
NAMED = "causal_graph_generation_with_node_names"


@pytest.mark.parametrize("named", [False, True])
def test_published_results_and_exports(named, monkeypatch, capsys) -> None:
    flags = ["--source", "published"]
    if named:
        flags.append("--with-nodes")
        rows = get_paper_results("deterministic", NAMED, repo="published")
    else:
        rows = get_paper_results(repo="published")

    assert len(rows) == 10
    assert sum(r["n"] for r in rows.values()) == (2898 if named else 2899)
    assert sum(r["coverage"]["empty"] for r in rows.values()) == (13 if named else 1)
    assert rows[QWEN]["coverage"] == {
        "total": 292,
        "missing": 22 if named else 21,
        "unparseable": 0,
        "empty": 2 if named else 0,
    }
    monkeypatch.setattr(sys, "argv", ["recite", "results", *flags, "--format", "plain"])
    cli.main()
    text = capsys.readouterr().out
    assert ("±" in text) == (not named)
    for model, metrics in rows.items():
        expected = (270 if named else 271) if model == QWEN else 292
        line = next(line for line in text.splitlines() if line.startswith(model))
        assert int(line.split()[-1]) == metrics["n"] == expected
        counts = metrics["coverage"]
        assert expected + counts["unparseable"] + counts["missing"] == counts["total"] == 292

    monkeypatch.setattr(sys, "argv", ["recite", "export", *flags])
    cli.main()
    assert json.loads(capsys.readouterr().out) == rows


def test_published_rejects_unavailable_tables(monkeypatch) -> None:
    with pytest.raises(ValueError, match="Table 3"):
        get_paper_results("fine_grained", NAMED, repo="published")
    for flags in (
        ["--deterministic"],
        ["--with-nodes", "--fine-grained"],
        ["--judge-model", "other"],
    ):
        monkeypatch.setattr(sys, "argv", ["recite", "export", "--source", "published", *flags])
        with pytest.raises(SystemExit, match="2"):
            cli.main()


def test_deterministic_counts_across_sources(monkeypatch, tmp_path: Path) -> None:
    # Six articles. One missing, three unreadable, one empty and one corrected.
    edges = [{"source": "A", "sink": "B"}]
    samples = [SimpleNamespace(id=i, edges=edges) for i in range(1, 7)]
    answers = [
        ("broken", ""),
        ("{}", ""),
        ('{"relationships": null}', ""),
        ("```json\n[]\n```", ""),
        ("broken", json.dumps({"relationships": edges})),
    ]
    records = [
        {
            "sample_id": i,
            "task_type": NAMED,
            "model": QWEN,
            "response_answer": raw,
            "corrected_answer": fixed,
        }
        for i, (raw, fixed) in enumerate(answers, 1)
    ]
    monkeypatch.setattr(
        dataset, "load_responses", lambda repo: [SimpleNamespace(**r) for r in records]
    )
    monkeypatch.setattr(dataset, "load_dataset", lambda repo: samples)
    monkeypatch.setattr(cli, "load_recite_dataset", lambda: samples)
    # Isolate which rows reach scoring, independent of the CDT implementation.
    monkeypatch.setattr(
        helpers, "calculate_graph_metrics", lambda gold, pred: (0, 0, float(bool(pred)), 0, 0)
    )

    db = tmp_path / "results.db"
    helpers.create_db(db)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executemany(
            "INSERT INTO causal_graphs (sample_id, corrected_json) VALUES (?, ?)",
            [(s.id, json.dumps(edges)) for s in samples],
        )
        conn.executemany(
            "INSERT INTO benchmark_responses (sample_id, task_type, model, response_answer, corrected_answer) "
            "VALUES (:sample_id, :task_type, :model, :response_answer, :corrected_answer)",
            records,
        )
    pq.write_table(pa.Table.from_pylist(records), tmp_path / "responses.parquet")
    for source in ("hf", str(db), str(tmp_path)):
        row = cli._get_results_from_source(source, "deterministic", NAMED)[QWEN]
        assert row["n"] == 2
        assert row["f1"]["mean"] == 0.5
        if source == str(db):
            assert row["sample_count"] == row["n"]
