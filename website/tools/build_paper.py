"""Reapply the ACL 2026 scoring conventions to the original site's static data."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pyarrow.parquet as pq
import yaml
from recite.dataset import _get_overall_scores

type Record = dict[str, Any]
type Edge = tuple[str, str]

MODELS = {
    "anthropic/claude-opus-4.5": "opus",
    "openai/gpt-5.2": "gpt",
    "google/gemini-3-pro-preview": "gempro",
    "z-ai/glm-4.7": "glm",
    "moonshotai/kimi-k2-thinking": "kimi",
    "google/gemini-3-flash-preview": "flash",
    "deepseek/deepseek-r1": "r1",
    "qwen/qwq-32b": "qwq",
    "qwen/qwen2.5-32b-instruct": "qwen",
    "meta-llama/llama-3.1-8b-instruct": "llama",
}
HASHES = {
    "test": "72b08e2bb4d1f4b440929468c3b06a387d65cd027d79e4524f790a7b3a4bf147",
    "responses": "ed686a853a2c495030ab40ad20555da54b10dbdffc7d8d09ebdb658385d0bcbe",
    "evaluations": "81c115259a72dc90e6ef9739f48ce880095d363a8db118535f0fa6c642d11f53",
}
ORIGINAL = "438274ebefaf9ce7c30d4574e43ce7a89112b418a7b04b72993b65e5d1141225"
PRIMARY = "fine_grained_deepseek/deepseek-v3.2"
NAMED = "causal_graph_generation_with_node_names"


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected input revision for {path}")


def dump(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def archived(z: ZipFile, key: str, method: str) -> Record:
    text = z.read(f"recite-page/data/{key}.js").decode().strip()
    return json.loads(text.removeprefix(f"RECITE.{method}(").removesuffix(")"))


def table3(answer: str) -> list[float]:
    match = re.search(r"```yaml\s*(.*?)\s*```", answer, re.DOTALL)
    obj = yaml.load(
        match[1] if match else answer,
        Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader),
    )
    v = _get_overall_scores(obj)
    # This is the SHD convention that reproduces Table 3, including its SD.
    shd = v["shd_fp"] + v["shd_fn"]

    def count(key: str) -> int:
        items = obj.get(key, [])
        return len(items[key] if isinstance(items, dict) else items)

    n = max(count("node_precision_evaluations"), count("node_recall_evaluations"))
    return [
        v["overall_f1"],
        v["overall_precision"],
        v["overall_recall"],
        v["node_f1"],
        v["edge_f1"],
        shd,
        v["node_precision"],
        v["node_recall"],
        v["edge_precision"],
        v["edge_recall"],
        shd / max(n * (n - 1), 1),
    ]


def table4(reference: set[Edge], prediction: set[Edge]) -> list[float]:
    """Historical CDT outputs on binary adjacency matrices, including the diagonal."""
    n = len({name for edge in reference | prediction for name in edge})
    prevalence = len(reference) / n**2
    overlap = len(reference & prediction)
    if prediction:
        # Precision-recall curve points at thresholds 0, 1, plus the endpoint.
        p, r = overlap / len(prediction), overlap / len(reference)
        area = (p + r + (1 - r) * prevalence) / 2
        coordinate_mean = (prevalence + 1 + p + r + 1 + 0) / 6
    else:
        area = (1 + prevalence) / 2
        coordinate_mean = (prevalence + 1 + 1 + 0) / 4
    f1 = 2 * area * coordinate_mean / (area + coordinate_mean)
    # A reversed edge is a deletion and an insertion.
    return [f1, len(reference ^ prediction), area, coordinate_mean]


def named_edges(response: Record, names: list[str]) -> list[Edge]:
    text = response["corrected_answer"] or response["response_answer"]
    if "```" in text:
        text = text.split("```json" if "```json" in text else "```", 1)[1].split("```")[
            0
        ]
    obj = json.loads(text)
    edges = obj if isinstance(obj, list) else obj["relationships"]
    ids = dict(enumerate(names, 1))

    def node(v: Any) -> str:
        if v is None:
            return "__recite_invalid_node__"
        return ids.get(v, str(v)) if isinstance(v, int) else str(v)

    pairs = [
        (node(e.get("source")), node(e.get("sink") or e.get("target"))) for e in edges
    ]
    return list(dict.fromkeys(pairs))


def build(archive: Path, tables: Path, output: Path) -> None:
    verify(archive, ORIGINAL)
    for name, digest in HASHES.items():
        verify(tables / f"{name}.parquet", digest)
    gold = {z["id"]: z for z in pq.read_table(tables / "test.parquet").to_pylist()}
    primary = {}
    for z in pq.read_table(
        tables / "evaluations.parquet",
        columns=["sample_id", "model", "evaluation_answer"],
        filters=[
            ("evaluator_type", "=", PRIMARY),
            ("task_type", "=", "causal_graph_generation"),
        ],
    ).to_pylist():
        key = (z["sample_id"], MODELS[z["model"]])
        if key in primary:
            raise ValueError(f"Repeated judge result {key}")
        primary[key] = table3(z["evaluation_answer"])

    named = {}
    columns = [
        "sample_id",
        "model",
        "task_type",
        "response_answer",
        "corrected_answer",
        "id",
    ]
    row_number = 0
    for batch in pq.ParquetFile(tables / "responses.parquet").iter_batches(
        128, columns=columns
    ):
        for z in batch.to_pylist():
            if z["task_type"] == NAMED and z["model"] in MODELS:
                key = (z["sample_id"], MODELS[z["model"]])
                if key in named:
                    raise ValueError(f"Repeated named answer {key}")
                named[key] = (row_number, z)
            row_number += 1

    files: dict[str, str] = {}
    with ZipFile(archive) as z:
        index = archived(z, "index", "index")
        keys = [m["key"] for m in index["models"]]
        assert len(primary) == 2899 and len(named) == 2898
        assert list(gold) == [r["id"] for r in index["samples"]]
        for r in index["samples"]:
            i = r["id"]
            item = archived(z, f"s/{i}", "sample")
            ref = gold[i]
            reference = {(e["source"], e["target"]) for e in ref["edges"]}
            names = sorted(ref["nodes"])
            assert [x[0] for x in item["n"]] == names
            assert r["p"] == ref["source"]
            # The ZIP's OpenAlex snapshot and random baseline are outside the paper.
            for field in ("f", "w", "b"):
                r.pop(field)
            r["c"] = len(ref["input_text"])
            labels = list(json.loads(ref["node_explicitness"]).values())
            r["coverage"] = [sum(x in (1, 2) for x in labels), len(labels)]
            r["x"] = r["coverage"][0] / len(labels)
            r["xs"] = ref["explicitness"]
            item["named"] = {}
            for model, values in zip(keys, r["m"], strict=True):
                if values is None:
                    continue
                graph = item["m"][model]
                for flag in ("cut", "made", "stray", "changed"):
                    graph.pop(flag, None)
                standard = primary.pop((i, model))
                assert all(
                    abs(a - b) < 0.00000051 for a, b in zip(values[:5], standard[:5])
                )
                values[:6] = standard[:6]
                values.extend(standard[6:])
                source = named.pop((i, model), None)
                if source is None:
                    assert (i, model) == (231, "qwen")
                    values.extend([None, None])
                    continue
                row, response = source
                edges = named_edges(response, names)
                metric = table4(reference, set(edges))
                values[6:8] = metric[:2]
                values.extend(metric[2:])
                lookup = {name: k for k, name in enumerate(names)}
                pairs = [[lookup.get(a, a), lookup.get(b, b)] for a, b in edges]
                item["named"][model] = {
                    "id": response["id"],
                    "row": row,
                    "edges": pairs,
                }
            files[f"s/{i}.js"] = f"RECITE.sample({dump(item)})\n"
    assert not primary and not named
    samples = index.pop("samples")
    # Keep each sample on its own line for reviewable diffs.
    body = ",\n".join(map(dump, samples))
    files["index.js"] = (
        "RECITE.index(" + dump(index)[:-1] + ',"samples":[\n' + body + "\n]})\n"
    )
    for path, data in files.items():
        (output / path).parent.mkdir(exist_ok=True, parents=True)
        (output / path).write_text(data, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("tables", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parents[1] / "data"
    )
    args = parser.parse_args()
    build(args.archive, args.tables, args.output)
