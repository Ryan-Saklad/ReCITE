"""One judge per aggregate, one response per cross-judge comparison."""

import json
import sqlite3
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from recite import cli, dataset
from recite.analysis.judge_comparison import load_judge_scores
from recite.helpers import create_db

TASK = "causal_graph_generation"
PRIMARY = "deepseek/deepseek-v3.2"
OTHER = "google/gemini-3-flash-preview"
MODEL = "deepseek/deepseek-r1"
FIXTURES = Path(__file__).parent / "fixtures" / "acl2026"


@pytest.fixture
def evaluations() -> list[dataset.Evaluation]:
    # One released evaluation plus controlled decoys on the same response and another task.
    primary = dataset.Evaluation(
        id=30249,
        response_id=2198,
        sample_id=90,
        model=MODEL,
        task_type=TASK,
        evaluator_type=f"fine_grained_{PRIMARY}",
        score=0.0,
        evaluation_answer=(FIXTURES / "evaluation-30249.yaml").read_text(encoding="utf-8"),
        evaluation_reasoning="",
        evaluation_date="",
    )
    other = replace(
        primary,
        id=2,
        evaluator_type=f"fine_grained_{OTHER}",
        evaluation_answer="```yaml\nnode_recall_evaluations: []\n```",
    )
    return [
        primary,
        other,
        replace(other, id=3, evaluator_type=f"fine_grained_{PRIMARY}-preview"),
        replace(primary, id=4, response_id=2199, task_type="other_task"),
        replace(primary, id=5, evaluator_type="graph_similarity", score=0.75),
    ]


def write_db(path: Path, rows: list[dataset.Evaluation]) -> None:
    create_db(path)
    conn = sqlite3.connect(path)
    try:
        for row in rows:
            conn.execute(
                "INSERT OR IGNORE INTO benchmark_responses (id, sample_id, model, task_type)"
                " VALUES (?, ?, ?, ?)",
                (row.response_id, row.sample_id, row.model, row.task_type),
            )
            conn.execute(
                "INSERT INTO benchmark_evaluations"
                " (id, response_id, evaluator_type, score, evaluation_answer) VALUES (?, ?, ?, ?, ?)",
                (row.id, row.response_id, row.evaluator_type, row.score, row.evaluation_answer),
            )
        conn.commit()
    finally:
        conn.close()


@pytest.fixture(params=["hf", "sqlite", "parquet"])
def source(request, tmp_path, monkeypatch, evaluations) -> str:
    if request.param == "hf":
        monkeypatch.setattr(dataset, "load_evaluations", lambda repo: evaluations)
        return "hf"
    if request.param == "sqlite":
        path = tmp_path / "scores.db"
        write_db(path, evaluations)
        return str(path)
    table = pa.Table.from_pylist([asdict(row) for row in evaluations])
    pq.write_table(table, tmp_path / "evaluations.parquet")
    return str(tmp_path)


def test_exact_judge_and_task_across_sources(source, monkeypatch) -> None:
    # A setting for new evaluations must not silently change the paper comparison.
    monkeypatch.setenv("RECITE_JUDGE_MODEL", OTHER)
    default = cli._get_results_from_source(source, "fine_grained", TASK)
    assert default == cli._get_results_from_source(source, "fine_grained", TASK, PRIMARY)
    assert default[MODEL]["n"] == 1
    assert default[MODEL]["f1"]["mean"] == pytest.approx(2567 / 4876)
    alt = cli._get_results_from_source(source, "fine_grained", TASK, OTHER)
    assert alt[MODEL]["n"] == 1
    assert alt[MODEL]["f1"]["mean"] == 0
    assert cli._get_results_from_source(source, "fine_grained", TASK, "missing") == {}
    similarity = cli._get_results_from_source(source, "graph_similarity", TASK)
    assert similarity[MODEL]["score"]["mean"] == 0.75


def test_results_and_export_use_same_judge(source, monkeypatch, capsys, tmp_path) -> None:
    args = ["--source", source, "--fine-grained", "--judge-model", OTHER]
    monkeypatch.setattr(sys, "argv", ["recite", "results", *args])
    cli.main()
    text = capsys.readouterr().out
    assert OTHER in text and MODEL in text and "0.000±0.000" in text
    assert "0.526" not in text

    path = tmp_path / "results.json"
    monkeypatch.setattr(sys, "argv", ["recite", "export", *args, "-o", str(path)])
    cli.main()
    assert json.loads(path.read_text())[MODEL]["f1"]["mean"] == 0
    capsys.readouterr()

    monkeypatch.setattr(sys, "argv", ["recite", "export", "--source", source])
    cli.main()
    exported = json.loads(capsys.readouterr().out)
    assert exported[MODEL]["f1"]["mean"] == pytest.approx(2567 / 4876)


def test_paper_report_uses_paper_judge_unless_overridden(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(cli, "DEFAULT_JUDGE_MODEL", OTHER)
    monkeypatch.setattr(cli, "analyze_paper_artifacts", lambda args: seen.append(args.judge_model))
    command = ["recite", "analyze", "paper-artifacts"]
    monkeypatch.setattr(sys, "argv", command)
    cli.main()
    monkeypatch.setattr(sys, "argv", [*command, "--judge-model", OTHER])
    cli.main()
    assert seen == [PRIMARY, OTHER]


def test_invalid_judge_combinations(monkeypatch) -> None:
    assert dataset.get_paper_results(
        repo="published", judge_model=PRIMARY
    ) == dataset.get_paper_results(repo="published")
    with pytest.raises(ValueError, match="published"):
        dataset.get_paper_results(repo="published", judge_model=OTHER)
    with pytest.raises(ValueError, match="fine-grained"):
        dataset.get_paper_results("deterministic", judge_model=OTHER)
    with pytest.raises(ValueError, match="empty"):
        dataset.get_paper_results(judge_model=" ")
    for cmd in ("results", "export"):
        monkeypatch.setattr(sys, "argv", ["recite", cmd, "--with-nodes", "--judge-model", OTHER])
        with pytest.raises(SystemExit, match="2"):
            cli.main()


def test_judge_comparison_pairs_only_identical_responses(evaluations, tmp_path) -> None:
    db = tmp_path / "comparisons.db"
    first, second = evaluations[:2]
    write_db(
        db,
        [
            first,
            second,
            replace(first, id=6, response_id=2200),
            replace(second, id=7, response_id=2201),
            replace(first, id=8, response_id=2202, task_type="other_task"),
            replace(first, id=9, evaluator_type="fineXgrainedYdecoy"),
        ],
    )
    scores = load_judge_scores(str(db), TASK)
    assert len(scores) == 3
    assert scores[MODEL, 90, 2198] == pytest.approx({PRIMARY: 2567 / 4876, OTHER: 0})
    assert set(scores[MODEL, 90, 2200]) == {PRIMARY}
    assert set(scores[MODEL, 90, 2201]) == {OTHER}


def test_ambiguous_judge_pair_is_rejected(evaluations, tmp_path) -> None:
    db = tmp_path / "duplicate.db"
    write_db(db, [evaluations[0], replace(evaluations[0], id=7)])
    with pytest.raises(ValueError, match="response 2198"):
        load_judge_scores(str(db), TASK)
