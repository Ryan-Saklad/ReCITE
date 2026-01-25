"""Benchmark runner for ReCITE causal graph generation evaluation."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from datetime import datetime
from typing import Any

from .helpers import load_prompt, nodes_to_node_dict, create_db, db_connect, get_default_db_path
from .openrouter import call_openrouter, call_openrouter_with_prefill, OpenRouterModelUnavailable

DEFAULT_DB_PATH = get_default_db_path()


def prepare_causal_graph_prompt(nodes: set[str], provide_node_names: bool = False) -> str:
    """Prepare the causal graph generation prompt."""
    if provide_node_names:
        template = load_prompt("causal_graph_generation_with_node_names")
        node_dict = nodes_to_node_dict(nodes)
        return template.replace("NODE_JSON", json.dumps(node_dict))
    else:
        template = load_prompt("causal_graph_generation")
        return template.replace("NUM_NODES", str(len(nodes)))


async def generate_causal_graph(
    text: str,
    nodes: set[str],
    model: str,
    provide_node_names: bool = False,
    temperature: float | None = None,
    max_tokens: int = 100000,
    extra_body: dict[str, Any] | None = None,
) -> tuple[str | None, str | None, str]:
    """Generate a causal graph for the given text using the specified model.

    Returns:
        Tuple of (answer, reasoning, finish_reason)
    """
    prompt = prepare_causal_graph_prompt(nodes, provide_node_names)
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": text},
        {"role": "assistant", "content": "<think>"},
    ]

    result = await call_openrouter_with_prefill(
        messages,
        model,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body=extra_body,
    )
    return result.answer, result.reasoning, result.finish_reason


def process_answer(answer: str | None) -> str | None:
    """Clean up model answer by removing markdown wrappers."""
    if not answer:
        return None

    answer = answer.strip()
    if answer.startswith("\\boxed{") and answer.endswith("}"):
        answer = answer[len("\\boxed{") : -1]
    if answer.startswith("```json") and answer.endswith("```"):
        answer = answer[len("```json") : -len("```")]

    return answer


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_RELATIONSHIP_KEYS = ("relationships", "edges", "relations", "links", "graph")
_EDGE_KEYS = ("source", "sink", "target", "from", "to", "cause", "effect")


def _iter_json_objects(text: str) -> list[Any]:
    decoder = json.JSONDecoder()
    objects: list[Any] = []
    idx = 0
    while idx < len(text):
        if text[idx] not in "{[":
            idx += 1
            continue
        try:
            obj, end = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            idx += 1
            continue
        objects.append(obj)
        idx += max(end, 1)
    return objects


def _parse_edge_string(value: str) -> dict[str, Any] | None:
    for token in ("->", "=>"):
        if token in value:
            left, right = value.split(token, 1)
            return {"source": left.strip(), "sink": right.strip()}
    return None


def _coerce_node_value(value: Any, name_to_id: dict[str, int] | None) -> Any:
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
        if name_to_id and stripped in name_to_id:
            return name_to_id[stripped]
        return stripped
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _is_valid_node_value(value: Any, nodes_provided: bool, name_to_id: dict[str, int] | None) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        if not nodes_provided or not name_to_id:
            return True
        return 1 <= value <= len(name_to_id)
    if isinstance(value, float):
        if not value.is_integer():
            return False
        return _is_valid_node_value(int(value), nodes_provided, name_to_id)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return False
        if nodes_provided and name_to_id:
            if stripped.isdigit():
                value_int = int(stripped)
                return 1 <= value_int <= len(name_to_id)
            return stripped in name_to_id
        return True
    return False


def _normalize_two_key_relationships(
    relationships: list[Any],
    nodes_provided: bool,
    name_to_id: dict[str, int] | None,
) -> list[dict[str, Any]] | None:
    if not relationships or not all(isinstance(rel, dict) for rel in relationships):
        return None

    edges: list[dict[str, Any]] = []
    for rel in relationships:
        items = list(rel.items())
        if len(items) != 2:
            return None
        (_, left), (_, right) = items
        if not _is_valid_node_value(left, nodes_provided, name_to_id):
            return None
        if not _is_valid_node_value(right, nodes_provided, name_to_id):
            return None
        source = _coerce_node_value(left, name_to_id) if nodes_provided else left
        sink = _coerce_node_value(right, name_to_id) if nodes_provided else right
        edges.append({"source": source, "sink": sink})

    return _dedupe_relationships(edges)


def _normalize_relationship(rel: Any) -> dict[str, Any]:
    if isinstance(rel, dict):
        source = rel.get("source")
        sink = rel.get("sink")
        if sink is None:
            sink = rel.get("target")
        if source is None:
            source = rel.get("from") or rel.get("cause")
        if sink is None:
            sink = rel.get("to") or rel.get("effect")
        return {"source": source, "sink": sink}
    if isinstance(rel, (list, tuple)) and len(rel) >= 2:
        return {"source": rel[0], "sink": rel[1]}
    if isinstance(rel, str):
        parsed = _parse_edge_string(rel)
        if parsed:
            return parsed
    return {"source": None, "sink": None}


def _dedupe_relationships(relationships: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, Any]] = []
    for rel in relationships:
        source = rel.get("source")
        sink = rel.get("sink")
        key = (repr(source), repr(sink))
        if key in seen:
            continue
        seen.add(key)
        unique.append(rel)
    return unique


def _normalize_graph_payload(
    raw: Any,
    nodes_provided: bool,
    name_to_id: dict[str, int] | None,
) -> dict[str, Any] | None:
    relationships: Any = None
    if isinstance(raw, list):
        relationships = raw
    elif isinstance(raw, dict):
        for key in _RELATIONSHIP_KEYS:
            if key in raw:
                relationships = raw[key]
                break
        if relationships is None and any(k in raw for k in _EDGE_KEYS):
            relationships = [raw]
        if relationships is None and len(raw) == 2:
            relationships = [raw]
    if relationships is None or not isinstance(relationships, list):
        return None

    normalized: list[dict[str, Any]] = []
    has_valid_edge = False
    for rel in relationships:
        edge = _normalize_relationship(rel)
        if nodes_provided:
            edge["source"] = _coerce_node_value(edge.get("source"), name_to_id)
            edge["sink"] = _coerce_node_value(edge.get("sink"), name_to_id)
        normalized.append(edge)
        if edge.get("source") is not None and edge.get("sink") is not None:
            has_valid_edge = True

    if has_valid_edge:
        return {"relationships": _dedupe_relationships(normalized)}

    strict_edges = _normalize_two_key_relationships(relationships, nodes_provided, name_to_id)
    if strict_edges:
        return {"relationships": strict_edges}

    return None


def _extract_graph_from_text(
    text: str | None,
    nodes_provided: bool,
    name_to_id: dict[str, int] | None,
) -> dict[str, Any] | None:
    if not text:
        return None

    segments: list[str] = []
    for match in _JSON_FENCE_RE.finditer(text):
        segment = match.group(1).strip()
        if segment:
            segments.append(segment)

    if "```json" in text and not segments:
        segments.append(text.split("```json", 1)[1])

    segments.append(text)

    for segment in reversed(segments):
        candidates = _iter_json_objects(segment)
        for candidate in reversed(candidates):
            normalized = _normalize_graph_payload(candidate, nodes_provided, name_to_id)
            if normalized:
                return normalized
    return None


async def _update_corrected_answer(
    answer_id: int,
    corrected_data: dict[str, Any],
    db_path: str,
    attempts: int = 5,
) -> None:
    payload = json.dumps(corrected_data)
    for attempt in range(attempts):
        try:
            async with db_connect(db_path) as db:
                await db.execute(
                    "UPDATE benchmark_responses SET corrected_answer = ? WHERE id = ?",
                    (payload, answer_id)
                )
                await db.commit()
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() or attempt >= attempts - 1:
                raise
            await asyncio.sleep(0.5 * (2 ** attempt))


def validate_graph_response(
    answer: str | None,
    provide_node_names: bool = False,
    num_nodes: int | None = None,
) -> bool:
    """Check if the model response is valid JSON with correct structure."""
    processed = process_answer(answer)
    if not processed:
        return False

    try:
        data = json.loads(processed)
        if "relationships" not in data:
            return False

        relationships = data["relationships"]
        if not isinstance(relationships, list):
            return False

        for rel in relationships:
            if not isinstance(rel, dict) or "source" not in rel or "sink" not in rel:
                return False
            if provide_node_names:
                if not isinstance(rel["source"], int) or not isinstance(rel["sink"], int):
                    return False
                if num_nodes and not (1 <= rel["source"] <= num_nodes and 1 <= rel["sink"] <= num_nodes):
                    return False

        return True
    except json.JSONDecodeError:
        return False


async def insert_response_to_db(
    sample_id: int,
    answer: str | None,
    reasoning: str | None,
    model: str,
    task_type: str,
    valid_format: bool,
    finish_reason: str | None,
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    """Insert a benchmark response into the database and return its ID."""
    create_db(db_path)

    async with db_connect(db_path) as db:
        cursor = await db.execute(
            """
            INSERT INTO benchmark_responses
            (sample_id, response_date, task_type, model, response_reasoning, response_answer, finish_reason, valid_format)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (sample_id, datetime.now().isoformat(), task_type, model, reasoning, answer, finish_reason, int(valid_format)),
        )
        await db.commit()
        return cursor.lastrowid  # type: ignore


async def correct_causal_graph(
    answer_id: int,
    model: str,
    db_path: str = DEFAULT_DB_PATH,
) -> dict | None:
    """Correct a malformed causal graph response using an LLM.

    Args:
        answer_id: ID of the benchmark response to correct
        model: Model to use for correction
        db_path: Path to SQLite database

    Returns:
        Corrected JSON dict or None if correction failed
    """
    async with db_connect(db_path) as db:
        cursor = await db.execute(
            "SELECT response_reasoning, response_answer, valid_format, task_type FROM benchmark_responses WHERE id = ?",
            (answer_id,)
        )
        result = await cursor.fetchone()
        if not result or (result[0] is None and result[1] is None):
            raise ValueError(f"No benchmark response found with ID {answer_id}")

    reasoning, answer, valid_format, task_type = result
    is_valid = valid_format == 1
    nodes_provided = task_type == "causal_graph_generation_with_node_names"

    if is_valid:
        return None

    response = (reasoning or "") + (answer or "")

    if nodes_provided:
        # Get the node names from ground truth
        async with db_connect(db_path) as db:
            cursor = await db.execute(
                """
                SELECT cg.corrected_json
                FROM benchmark_responses br
                JOIN causal_graphs cg ON br.sample_id = cg.sample_id
                WHERE br.id = ?
                """,
                (answer_id,)
            )
            result = await cursor.fetchone()
            if not result:
                raise ValueError(f"No causal graph found for benchmark response ID {answer_id}")

            corrected_json = result[0]
            corrected_data: list[dict[str, str]] = json.loads(corrected_json)
            nodes = set()
            for rel in corrected_data:
                source = rel.get("source")
                sink = rel.get("sink") or rel.get("target")
                if source is not None:
                    nodes.add(source)
                if sink is not None:
                    nodes.add(sink)

        system_prompt = load_prompt("correct_causal_graph_with_nodes")
        node_dict = nodes_to_node_dict(nodes)
        system_prompt = system_prompt.replace("NODE_JSON", json.dumps(node_dict))
        name_to_id = {node["name"]: node["id"] for node in node_dict["nodes"]}
    else:
        system_prompt = load_prompt("correct_causal_graph")
        name_to_id = None

    extracted = _extract_graph_from_text(response, nodes_provided, name_to_id)
    if extracted:
        await _update_corrected_answer(answer_id, extracted, db_path)
        return extracted

    # Truncate response to characters after index 5000 (matches original implementation)
    if len(response) > 5000:
        response = response[5000:]

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": response}
    ]

    try:
        result = await call_openrouter(messages, model, max_tokens=10000, include_reasoning=False)

        if result.finish_reason != "stop":
            raise RuntimeError(f"Model finished with reason {result.finish_reason}")

        corrected_json_str = (result.answer or "").strip()
        corrected_data = _extract_graph_from_text(corrected_json_str, nodes_provided, name_to_id)
        if not corrected_data:
            raise RuntimeError("Correction model returned invalid JSON")

        # Update the database
        await _update_corrected_answer(answer_id, corrected_data, db_path)

        return corrected_data

    except Exception as e:
        print(f"Error correcting causal graph for ID {answer_id}: {e}")
        return None


async def run_benchmark_for_sample(
    sample_id: int,
    input_text: str,
    ground_truth_edges: list[dict[str, str]],
    model: str,
    provide_node_names: bool = False,
    temperature: float | None = None,
    max_tokens: int = 100000,
    db_path: str = DEFAULT_DB_PATH,
    correction_model: str | None = None,
    skip_if_exists: bool = True,
    extra_body: dict[str, Any] | None = None,
) -> int | None:
    """Run the benchmark for a single sample.

    Args:
        sample_id: Unique identifier for this sample
        input_text: The text to generate a causal graph from
        ground_truth_edges: List of edges with 'source' and 'sink'/'target' keys
        model: Model identifier (e.g., "deepseek/deepseek-r1")
        provide_node_names: Whether to provide node names in the prompt
        temperature: Sampling temperature (omit to use provider default)
        max_tokens: Maximum tokens to generate
        db_path: Path to SQLite database
        correction_model: If provided, use this model to correct malformed responses
        skip_if_exists: If True, skip if response already exists for this sample/model/type

    Returns:
        The benchmark response ID, or None if failed
    """
    nodes = {
        node for edge in ground_truth_edges
        for node in (edge["source"], edge.get("sink") or edge.get("target"))
    }
    task_type = "causal_graph_generation_with_node_names" if provide_node_names else "causal_graph_generation"

    # Check if response already exists
    if skip_if_exists:
        async with db_connect(db_path) as db:
            cursor = await db.execute(
                """
                SELECT id FROM benchmark_responses
                WHERE sample_id = ? AND model = ? AND task_type = ?
                """,
                (sample_id, model, task_type),
            )
            existing = await cursor.fetchone()
            if existing:
                return existing[0]

    try:
        answer, reasoning, finish_reason = await generate_causal_graph(
            input_text,
            nodes,
            model,
            provide_node_names,
            temperature,
            max_tokens,
            extra_body=extra_body,
        )
        valid = validate_graph_response(answer, provide_node_names, len(nodes))

        response_id = await insert_response_to_db(
            sample_id, answer, reasoning, model, task_type, valid, finish_reason, db_path
        )

        # Auto-correct if invalid and correction_model is provided
        if not valid and correction_model:
            print(f"Response {response_id} has invalid format, attempting correction...")
            corrected = await correct_causal_graph(response_id, correction_model, db_path)
            if corrected:
                print(f"Successfully corrected response {response_id}")

        return response_id
    except OpenRouterModelUnavailable:
        raise
    except Exception as e:
        print(f"Error generating causal graph for sample {sample_id}: {e}")
        return None


async def run_benchmark(
    samples: list[dict[str, Any]],
    model: str,
    provide_node_names: bool = False,
    temperature: float | None = None,
    max_tokens: int = 100000,
    db_path: str = DEFAULT_DB_PATH,
    max_concurrent: int = 10,
    correction_model: str | None = None,
    skip_if_exists: bool = True,
    extra_body: dict[str, Any] | None = None,
) -> list[int | None]:
    """Run the benchmark for multiple samples.

    Args:
        samples: List of dicts with 'id', 'input_text', and 'edges' keys
        model: Model identifier (e.g., "deepseek/deepseek-r1")
        provide_node_names: Whether to provide node names in prompt
        temperature: Sampling temperature (omit to use provider default)
        max_tokens: Maximum tokens to generate
        db_path: Path to SQLite database
        max_concurrent: Maximum concurrent API calls
        correction_model: If provided, use this model to correct malformed responses
        skip_if_exists: If True, skip samples that already have responses

    Returns:
        List of benchmark response IDs (or None for failures)
    """
    semaphore = asyncio.Semaphore(max_concurrent)

    async def run_with_semaphore(sample: dict[str, Any]) -> int | None:
        async with semaphore:
            return await run_benchmark_for_sample(
                sample["id"],
                sample["input_text"],
                sample["edges"],
                model,
                provide_node_names,
                temperature,
                max_tokens,
                db_path,
                correction_model,
                skip_if_exists,
                extra_body=extra_body,
            )

    return await asyncio.gather(*[run_with_semaphore(s) for s in samples])
