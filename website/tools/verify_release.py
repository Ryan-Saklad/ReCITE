"""Check the frozen ACL release against local Parquet files without network access."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "acl2026"
MANIFEST = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))


def membership(tables: Path) -> list[dict[str, str]]:
    """Join evaluations to their actual standard response, including alternate judges."""
    models = {v: k for k, v in MANIFEST["models"].items()}
    judges = {v: k for k, v in MANIFEST["judges"].items()}
    tasks = {MANIFEST["standard_task"]: "standard", MANIFEST["named_task"]: "named"}
    rows = {}
    columns = ["sample_id", "model", "task_type", "id"]
    for r in pq.read_table(tables / "responses.parquet", columns=columns).to_pylist():
        if r["model"] not in models or r["task_type"] not in tasks:
            continue
        key = r["sample_id"], models[r["model"]]
        row = rows.setdefault(key, {"sample_id": str(key[0]), "model": key[1]})
        field = tasks[r["task_type"]]
        if field in row:
            raise ValueError(f"Duplicate {field} response for {key}")
        row[field] = str(r["id"])

    columns += ["response_id", "evaluator_type"]
    for r in pq.read_table(tables / "evaluations.parquet", columns=columns).to_pylist():
        if r["model"] not in models or r["task_type"] != MANIFEST["standard_task"]:
            continue
        judge = judges.get(r["evaluator_type"])
        if judge is None:
            continue
        key = r["sample_id"], models[r["model"]]
        row = rows[key]
        if row["standard"] != str(r["response_id"]) or judge in row:
            raise ValueError(f"Unmatched or duplicate {judge} evaluation for {key}")
        row[judge] = str(r["id"])

    fields = ["sample_id", "model", "standard", *MANIFEST["judges"], "named"]
    return [{field: rows[key].get(field, "") for field in fields} for key in sorted(rows)]


def verify(tables: Path) -> None:
    for name, digest in MANIFEST["sha256"].items():
        if name.endswith(".parquet"):
            with (tables / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Unexpected release file: {name}")
    with (FIXTURES / MANIFEST["membership"]).open(encoding="utf-8", newline="") as stream:
        frozen = list(csv.DictReader(stream))
    rows = membership(tables)
    if rows != frozen:
        raise ValueError("Response or judgment IDs differ from the frozen release")
    samples = pq.read_table(tables / "test.parquet", columns=["id"])["id"].to_pylist()
    if sorted(samples) != sorted({int(r["sample_id"]) for r in rows}):
        raise ValueError("Article IDs differ from the frozen release")

    for path in sorted(FIXTURES.glob("evaluation-*.yaml")):
        eid = int(path.stem.split("-")[1])
        result = pq.read_table(
            tables / "evaluations.parquet",
            columns=["evaluation_answer"],
            filters=[("id", "=", eid)],
        )
        if result["evaluation_answer"].to_pylist() != [path.read_text(encoding="utf-8")]:
            raise ValueError(f"Evaluation text differs for {eid}")

    example = json.loads((FIXTURES / "named.json").read_text(encoding="utf-8"))
    for key, name in [("reference", "test"), ("response", "responses")]:
        record = example[key]
        result = pq.read_table(
            tables / f"{name}.parquet", columns=list(record), filters=[("id", "=", record["id"])]
        )
        if result.to_pylist() != [record]:
            raise ValueError(f"Names-given {key} differs from the release")
    print(
        f"Verified {len(samples)} articles, {len(rows)} model/article pairs and scoring fixtures."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path, help="Directory with the three pinned Parquet files")
    verify(parser.parse_args().tables)
