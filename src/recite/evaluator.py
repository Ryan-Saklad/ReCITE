"""LLM-as-judge evaluation for ReCITE benchmark responses."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime
from typing import TypedDict, Literal, Any

import yaml

from .helpers import (
    load_prompt,
    create_db,
    db_connect,
    nodes_to_node_dict,
    get_default_db_path,
    get_default_judge_model,
    is_verbose,
)
from .openrouter import call_openrouter

DEFAULT_DB_PATH = get_default_db_path()

EvaluationType = Literal["node_precision", "node_recall", "edge_precision", "edge_recall"]


class FineGrainedNodeEval(TypedDict, total=False):
    node_number: int
    graph_evaluation: dict
    text_evaluation: dict
    importance_label: str
    presence_label: str
    semantic_label: str
    abstraction_label: str


class FineGrainedEdgeEval(TypedDict, total=False):
    edge_number: int
    graph_evaluation: dict
    text_evaluation: dict
    importance_label: str
    presence_label: str
    directionality_label: str
    abstraction_label: str


class FineGrainedResult(TypedDict, total=False):
    node_precision_evaluations: list[FineGrainedNodeEval]
    node_recall_evaluations: list[FineGrainedNodeEval]
    edge_precision_evaluations: list[FineGrainedEdgeEval]
    edge_recall_evaluations: list[FineGrainedEdgeEval]


def _coerce_node_id(value: object) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
    return None


def _convert_id_graph_to_names(answer_text: str, ground_truth_json: str) -> str:
    try:
        parsed = json.loads(answer_text)
    except json.JSONDecodeError:
        return answer_text

    if isinstance(parsed, list):
        relationships = parsed
    elif isinstance(parsed, dict):
        relationships = parsed.get("relationships")
    else:
        return answer_text

    if not isinstance(relationships, list):
        return answer_text

    try:
        gt_edges = json.loads(ground_truth_json)
    except json.JSONDecodeError:
        return answer_text

    if isinstance(gt_edges, dict):
        gt_edges = gt_edges.get("relationships") or gt_edges.get("edges") or []
    if not isinstance(gt_edges, list):
        return answer_text

    nodes: set[str] = set()
    for edge in gt_edges:
        if not isinstance(edge, dict):
            continue
        src = edge.get("source")
        snk = edge.get("sink") or edge.get("target")
        if src:
            nodes.add(src)
        if snk:
            nodes.add(snk)

    if not nodes:
        return answer_text

    node_dict = nodes_to_node_dict(nodes)
    id_to_name = {node["id"]: node["name"] for node in node_dict["nodes"]}

    converted = []
    changed = False
    for edge in relationships:
        if not isinstance(edge, dict):
            continue
        src = edge.get("source")
        snk = edge.get("sink") or edge.get("target")
        src_id = _coerce_node_id(src)
        snk_id = _coerce_node_id(snk)
        new_src = id_to_name.get(src_id) if src_id is not None else src
        new_snk = id_to_name.get(snk_id) if snk_id is not None else snk
        if new_src != src or new_snk != snk:
            changed = True
        converted.append({"source": new_src, "sink": new_snk})

    if not converted or not changed:
        return answer_text

    return json.dumps({"relationships": converted}, ensure_ascii=True)


def _extract_json_objects(text: str) -> list[dict]:
    """Extract JSON objects from text, ignoring extra prose."""
    cleaned = text.replace("```json", "").replace("```", "").strip()
    objects: list[dict] = []
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            objects.append(data)
            return objects
    except json.JSONDecodeError:
        pass

    depth = 0
    start_idx = None
    for idx, ch in enumerate(cleaned):
        if ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start_idx is not None:
                candidate = cleaned[start_idx : idx + 1]
                try:
                    data = json.loads(candidate)
                    if isinstance(data, dict):
                        objects.append(data)
                except json.JSONDecodeError:
                    pass
                start_idx = None

    return objects


def parse_fine_grained_yaml(answer: str) -> FineGrainedResult | None:
    """Parse fine-grained YAML output from LLM judge response."""
    match = re.search(r'```yaml\s*(.*?)\s*```', answer, re.DOTALL)
    if match:
        yaml_str = match.group(1)
    else:
        yaml_str = answer

    try:
        return yaml.safe_load(yaml_str)
    except yaml.YAMLError:
        return None


def _debug(message: str) -> None:
    if is_verbose():
        print(message, flush=True)


def _format_graph_for_prompt(graph_json: str) -> str:
    """Format graph JSON for evaluation prompts with numbered nodes/edges."""
    try:
        edges = json.loads(graph_json)
        if isinstance(edges, dict):
            edges = edges.get("relationships", [])

        nodes: set[str] = set()
        for edge in edges:
            nodes.add(edge["source"])
            target = edge.get("sink") or edge.get("target")
            if target:
                nodes.add(target)

        sorted_nodes = sorted(nodes)
        node_lines = [f"{i+1}. {node}" for i, node in enumerate(sorted_nodes)]

        edge_lines = []
        for i, edge in enumerate(edges):
            source = edge["source"]
            target = edge.get("sink") or edge.get("target")
            edge_lines.append(f"{i+1}. {source} -> {target}")

        return (
            f"Nodes:\n" + "\n".join(node_lines) + "\n\n"
            f"Edges:\n" + "\n".join(edge_lines)
        )
    except (json.JSONDecodeError, KeyError):
        return graph_json


async def run_fine_grained_evaluation(
    response_id: int,
    response_answer: str,
    ground_truth: str,
    input_text: str,
    evaluation_types: list[EvaluationType] | None = None,
    model: str = get_default_judge_model(),
    temperature: float | None = None,
    max_tokens: int = 30000,
    db_path: str = DEFAULT_DB_PATH,
    extra_body: dict[str, Any] | None = None,
) -> FineGrainedResult:
    """Run fine-grained LLM-as-judge evaluation with separate calls for each metric.

    Makes 4 separate LLM calls (node precision, node recall, edge precision, edge recall)
    to get detailed per-node and per-edge evaluations. Uses partial results table to
    save progress and resume interrupted evaluations.

    Args:
        response_id: ID of the benchmark response being evaluated
        response_answer: The model's generated causal graph JSON
        ground_truth: The ground truth causal graph JSON
        input_text: The original input text
        evaluation_types: Which evaluations to run (default: all 4)
        model: Evaluator model to use (via OpenRouter)
        temperature: Sampling temperature (omit to use provider default)
        max_tokens: Maximum tokens to generate per call
        db_path: Path to SQLite database

    Returns:
        Combined FineGrainedResult with all evaluation types
    """
    all_eval_types = ["node_precision", "node_recall", "edge_precision", "edge_recall"]
    if evaluation_types is None:
        evaluation_types = all_eval_types

    create_db(db_path)

    # Check for existing partial results
    existing_partials: dict[str, tuple[str, str]] = {}  # eval_type -> (result, reasoning)
    async with db_connect(db_path) as conn:
        cursor = await conn.execute(
            """
            SELECT eval_type, result, reasoning FROM fine_grained_partial
            WHERE response_id = ? AND evaluator_model = ?
            """,
            (response_id, model),
        )
        rows = await cursor.fetchall()
        for eval_type, result, reasoning in rows:
            if result:  # Only count if we have a result
                existing_partials[eval_type] = (result, reasoning)

    # Determine which eval types we still need to run
    needed_types = [et for et in evaluation_types if et not in existing_partials]

    if needed_types:
        _debug(
            f"[DEBUG] Response {response_id}: have {list(existing_partials.keys())}, need {needed_types}"
        )

    system_prompt = load_prompt("fine_grained_llm_judge").strip()
    formatted_gt = _format_graph_for_prompt(ground_truth)
    formatted_response = _format_graph_for_prompt(response_answer)

    async def run_single_evaluation(eval_type: EvaluationType) -> tuple[EvaluationType, dict | None, str | None]:
        eval_type_display = eval_type.replace("_", " ").title()
        user_message = (
            f"# Evaluation Type\n\n{eval_type_display}\n\n"
            f"# Original Text\n\n{input_text}\n\n"
            f"# Ground Truth Causal Graph\n\n{formatted_gt}\n\n"
            f"# Generated Causal Graph\n\n{formatted_response}"
        )

        result = await call_openrouter(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            include_reasoning=True,
            extra_body=extra_body,
        )

        answer_text = result.answer or result.reasoning
        if not answer_text:
            return eval_type, None, result.reasoning

        parsed = parse_fine_grained_yaml(answer_text)

        # Save to partial table immediately on success
        if parsed:
            key = f"{eval_type}_evaluations"
            if key in parsed:
                async with db_connect(db_path) as conn:
                    await conn.execute(
                        """
                        INSERT OR REPLACE INTO fine_grained_partial
                        (response_id, evaluator_model, eval_type, result, reasoning, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (response_id, model, eval_type, yaml.dump(parsed[key]), result.reasoning, datetime.now().isoformat()),
                    )
                    await conn.commit()
                _debug(f"[DEBUG] Saved partial {eval_type} for response {response_id}")

        return eval_type, parsed, result.reasoning

    # Run only the needed evaluation types concurrently
    if needed_types:
        tasks = [run_single_evaluation(et) for et in needed_types]
        _debug(f"[DEBUG] Running {len(tasks)} eval tasks for response {response_id}")
        results = await asyncio.gather(*tasks, return_exceptions=True)
        _debug(f"[DEBUG] Got {len(results)} results")
    else:
        results = []

    # Combine new results with existing partials
    combined_result: FineGrainedResult = {}
    all_reasoning: list[str] = []

    # Add existing partials
    for eval_type, (result_yaml, reasoning) in existing_partials.items():
        key = f"{eval_type}_evaluations"
        combined_result[key] = yaml.safe_load(result_yaml)
        if reasoning:
            all_reasoning.append(f"=== {eval_type} ===\n{reasoning}")

    # Add new results
    for result in results:
        if isinstance(result, Exception):
            _debug(f"[DEBUG] Exception in eval task: {result}")
            continue
        eval_type, parsed, reasoning = result
        if parsed:
            key = f"{eval_type}_evaluations"
            if key in parsed:
                combined_result[key] = parsed[key]
        if reasoning:
            all_reasoning.append(f"=== {eval_type} ===\n{reasoning}")

    # Only save to benchmark_evaluations if we have all 4 eval types
    expected_keys = {f"{et}_evaluations" for et in all_eval_types}
    have_keys = set(combined_result.keys())

    if expected_keys == have_keys:
        _debug(f"[DEBUG] All 4 complete for response {response_id}, saving to benchmark_evaluations")
        async with db_connect(db_path) as conn:
            combined_reasoning = "\n\n".join(all_reasoning) if all_reasoning else None
            await conn.execute(
                """
                INSERT INTO benchmark_evaluations
                (response_id, evaluation_date, evaluator_type, evaluation_answer, evaluation_reasoning)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    response_id,
                    datetime.now().isoformat(),
                    f"fine_grained_{model}",
                    yaml.dump(combined_result),
                    combined_reasoning,
                ),
            )
            # Clean up partials
            await conn.execute(
                "DELETE FROM fine_grained_partial WHERE response_id = ? AND evaluator_model = ?",
                (response_id, model),
            )
            await conn.commit()
        _debug(f"[DEBUG] DB commit done for response {response_id}")
    else:
        missing = expected_keys - have_keys
        _debug(f"[DEBUG] Response {response_id} incomplete, missing: {missing}")

    return combined_result


async def evaluate_all_responses(
    model: str = get_default_judge_model(),
    task_type: str = "causal_graph_generation",
    db_path: str = DEFAULT_DB_PATH,
    max_concurrent: int = 5,
    skip_if_exists: bool = True,
    sample_ids: list[int] | None = None,
    include_models: list[str] | None = None,
    exclude_models: list[str] | None = None,
    extra_body: dict[str, Any] | None = None,
) -> list[int]:
    """Evaluate all benchmark responses in the database with fine-grained LLM judging.

    Args:
        model: Evaluator model to use
        task_type: Filter responses by task type
        db_path: Path to SQLite database
        max_concurrent: Maximum concurrent evaluations
        skip_if_exists: Skip responses that already have evaluations

    Returns:
        List of response IDs that were evaluated
    """
    create_db(db_path)
    evaluator_type = f"fine_grained_{model}"

    async with db_connect(db_path) as conn:
        conditions = ["br.task_type = ?"]
        params: list[Any] = [task_type]

        if sample_ids:
            placeholders = ",".join("?" * len(sample_ids))
            conditions.append(f"br.sample_id IN ({placeholders})")
            params.extend(sample_ids)

        if include_models:
            placeholders = ",".join("?" * len(include_models))
            conditions.append(f"br.model IN ({placeholders})")
            params.extend(include_models)

        if exclude_models:
            placeholders = ",".join("?" * len(exclude_models))
            conditions.append(f"br.model NOT IN ({placeholders})")
            params.extend(exclude_models)

        where_clause = " AND ".join(conditions)
        base_query = f"""
            SELECT br.id, br.response_answer, br.corrected_answer, cg.corrected_json, cg.input_text
            FROM benchmark_responses br
            JOIN causal_graphs cg ON br.sample_id = cg.sample_id
            WHERE {where_clause}
        """

        if skip_if_exists:
            base_query += """
            AND NOT EXISTS (
                SELECT 1 FROM benchmark_evaluations be
                WHERE be.response_id = br.id AND be.evaluator_type = ?
            )
            """
            params.append(evaluator_type)

        cursor = await conn.execute(base_query, params)

        rows = await cursor.fetchall()

    evaluated_ids: list[int] = []
    semaphore = asyncio.Semaphore(max_concurrent)

    async def evaluate_one(row: tuple) -> int | None:
        async with semaphore:
            response_id, response_answer, corrected_answer, ground_truth, input_text = row
            answer_to_evaluate = corrected_answer or response_answer

            if not answer_to_evaluate or not ground_truth:
                return None

            if task_type == "causal_graph_generation_with_node_names":
                answer_to_evaluate = _convert_id_graph_to_names(answer_to_evaluate, ground_truth)

            try:
                await run_fine_grained_evaluation(
                    response_id=response_id,
                    response_answer=answer_to_evaluate,
                    ground_truth=ground_truth,
                    input_text=input_text,
                    model=model,
                    db_path=db_path,
                    extra_body=extra_body,
                )
                return response_id
            except Exception as e:
                print(f"Error evaluating response {response_id}: {e}")
                return None

    tasks = [evaluate_one(row) for row in rows]
    results = await asyncio.gather(*tasks)

    for result in results:
        if result is not None:
            evaluated_ids.append(result)

    return evaluated_ids
