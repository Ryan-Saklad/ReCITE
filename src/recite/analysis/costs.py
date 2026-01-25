"""Estimate token usage/cost for a cheap subset of ReCITE samples.

Fill in EXTRA_BODY_BY_MODEL with provider-specific settings for "highest thinking"
(e.g., reasoning effort / thinking budgets) as needed.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path
from statistics import mean
from typing import Any

from dotenv import load_dotenv

from recite import load_dataset
from recite.benchmark import prepare_causal_graph_prompt
from recite.helpers import load_prompt, get_default_judge_model
from recite.openrouter import call_openrouter, call_openrouter_with_prefill


BENCHMARK_MODELS = [
    "openai/gpt-5.2",
    "google/gemini-3-pro-preview",
    "anthropic/claude-opus-4.5",
]

FINE_GRAINED_JUDGE_MODEL = get_default_judge_model()

# Optional per-model OpenRouter extra body payloads for "highest thinking".
EXTRA_BODY_BY_MODEL: dict[str, dict[str, Any]] = {
    "openai/gpt-5.2": {"reasoning": {"effort": "xhigh"}},
    # Gemini thinking models support reasoning.max_tokens (see OpenRouter reasoning tokens docs).
    "google/gemini-3-pro-preview": {"reasoning": {"max_tokens": 64000}},
    # Anthropic reasoning is capped at 32k tokens; keep room for final output if routed to 32k providers.
    "anthropic/claude-opus-4.5": {"reasoning": {"max_tokens": 32000}, "verbosity": "high"},
    # GLM-4.7 supports reasoning tokens, but no documented max_tokens knob yet.
    "z-ai/glm-4.7": {"reasoning": {"enabled": True}},
}

DEFAULT_PER_BUCKET = 4
DEFAULT_BUCKETS = 3
DEFAULT_MAX_CONCURRENT = 3
DEFAULT_MAX_TOKENS = 100000


def _pick_evenly(items: list[tuple[int, int]], count: int) -> list[int]:
    if count <= 0:
        return []
    if count >= len(items):
        return [item_id for _, item_id in items]
    if count == 1:
        return [items[len(items) // 2][1]]

    last_index = len(items) - 1
    indices = [int(i * last_index / (count - 1)) for i in range(count)]
    picked = []
    for idx in indices:
        item_id = items[idx][1]
        if item_id not in picked:
            picked.append(item_id)
    return picked


def select_sample_ids(per_bucket: int, buckets: int) -> list[int]:
    dataset = load_dataset()
    lengths = sorted((len(s.input_text), s.id) for s in dataset)
    total = len(lengths)

    if buckets <= 1:
        return _pick_evenly(lengths, per_bucket)

    bucket_size = max(1, total // buckets)
    sample_ids: list[int] = []
    for b in range(buckets):
        start = b * bucket_size
        end = total if b == buckets - 1 else (b + 1) * bucket_size
        bucket = lengths[start:end]
        sample_ids.extend(_pick_evenly(bucket, per_bucket))

    return sorted(set(sample_ids))


async def _run_generation(
    model: str,
    samples: list,
    max_concurrent: int,
    temperature: float | None,
    max_tokens: int,
) -> dict[int, dict[str, Any]]:
    semaphore = asyncio.Semaphore(max_concurrent)
    extra_body = EXTRA_BODY_BY_MODEL.get(model)

    results: dict[int, dict[str, Any]] = {}

    async def run_one(sample) -> None:
        async with semaphore:
            nodes = {edge["source"] for edge in sample.edges}
            nodes |= {edge.get("sink") or edge.get("target") for edge in sample.edges}
            nodes.discard(None)
            prompt = prepare_causal_graph_prompt(nodes, provide_node_names=False)
            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": sample.input_text},
                {"role": "assistant", "content": "<think>"},
            ]
            result = await call_openrouter_with_prefill(
                messages,
                model,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=extra_body,
            )
            results[sample.id] = {
                "answer": result.answer or "",
                "usage": result.usage,
                "cost": result.cost,
            }

    tasks = [run_one(sample) for sample in samples]
    await asyncio.gather(*tasks)
    return results


async def _run_fine_grained_judge(
    samples: list,
    generated: dict[int, dict[str, Any]],
    max_concurrent: int,
    temperature: float | None,
    max_tokens: int,
) -> dict[int, dict[str, Any]]:
    semaphore = asyncio.Semaphore(max_concurrent)
    system_prompt = load_prompt("fine_grained_llm_judge").strip()
    extra_body = EXTRA_BODY_BY_MODEL.get(FINE_GRAINED_JUDGE_MODEL)
    eval_types = ["node_precision", "node_recall", "edge_precision", "edge_recall"]

    results: dict[int, dict[str, Any]] = {}

    async def run_one(sample) -> None:
        async with semaphore:
            gen_answer = generated.get(sample.id, {}).get("answer", "")
            formatted_gt = json.dumps(sample.edges)
            usage_total: dict[str, float] = {}
            cost_total = 0.0
            for eval_type in eval_types:
                eval_type_display = eval_type.replace("_", " ").title()
                user_message = (
                    f"# Evaluation Type\n\n{eval_type_display}\n\n"
                    f"# Original Text\n\n{sample.input_text}\n\n"
                    f"# Ground Truth Causal Graph\n\n{formatted_gt}\n\n"
                    f"# Generated Causal Graph\n\n{gen_answer}"
                )
                result = await call_openrouter(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message},
                    ],
                    model=FINE_GRAINED_JUDGE_MODEL,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    include_reasoning=True,
                    extra_body=extra_body,
                )
                if result.usage:
                    for key, val in result.usage.items():
                        if isinstance(val, (int, float)):
                            usage_total[key] = usage_total.get(key, 0.0) + float(val)
                if result.cost is not None:
                    cost_total += float(result.cost)
            results[sample.id] = {
                "usage": usage_total or None,
                "cost": cost_total,
            }

    tasks = [run_one(sample) for sample in samples]
    await asyncio.gather(*tasks)
    return results


def _summarize(records: dict[int, dict[str, Any]]) -> dict[str, Any]:
    usage_list = [r.get("usage") for r in records.values() if r.get("usage")]
    costs = [r.get("cost") for r in records.values() if r.get("cost") is not None]

    def avg(key: str) -> float | None:
        vals = [u.get(key) for u in usage_list if isinstance(u.get(key), (int, float))]
        return float(mean(vals)) if vals else None

    return {
        "avg_prompt_tokens": avg("prompt_tokens"),
        "avg_completion_tokens": avg("completion_tokens"),
        "avg_total_tokens": avg("total_tokens"),
        "avg_cost": float(mean(costs)) if costs else None,
        "samples": len(records),
    }


def run_cost_estimate(
    per_bucket: int = DEFAULT_PER_BUCKET,
    buckets: int = DEFAULT_BUCKETS,
    max_concurrent: int = DEFAULT_MAX_CONCURRENT,
    temperature: float | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    include_judge: bool = True,
) -> None:
    """Estimate token usage/costs over a small, representative subset."""
    load_dotenv(Path(__file__).resolve().parents[3] / ".env", override=True)
    if not os.getenv("OPENROUTER_API_KEY"):
        raise ValueError("OPENROUTER_API_KEY not found in environment variables")

    sample_ids = select_sample_ids(per_bucket, buckets)
    dataset = load_dataset().filter_by_ids(sample_ids)
    samples = list(dataset)

    print(f"Selected {len(samples)} samples: {sample_ids}")

    async def run_all() -> None:
        for model in BENCHMARK_MODELS:
            print(f"\nRunning generation cost estimate for {model}...")
            gen_results = await _run_generation(
                model=model,
                samples=samples,
                max_concurrent=max_concurrent,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            summary = _summarize(gen_results)
            print(json.dumps({"model": model, "summary": summary}, indent=2))

            if include_judge:
                print(f"Running fine-grained judge cost estimate with {FINE_GRAINED_JUDGE_MODEL}...")
                judge_results = await _run_fine_grained_judge(
                    samples=samples,
                    generated=gen_results,
                    max_concurrent=max_concurrent,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                judge_summary = _summarize(judge_results)
                print(json.dumps({"model": FINE_GRAINED_JUDGE_MODEL, "summary": judge_summary}, indent=2))

    asyncio.run(run_all())


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate ReCITE cost on a cheap subset")
    parser.add_argument("--per-bucket", type=int, default=DEFAULT_PER_BUCKET)
    parser.add_argument("--buckets", type=int, default=DEFAULT_BUCKETS)
    parser.add_argument("--max-concurrent", type=int, default=DEFAULT_MAX_CONCURRENT)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--no-judge", action="store_true")
    args = parser.parse_args()

    run_cost_estimate(
        per_bucket=args.per_bucket,
        buckets=args.buckets,
        max_concurrent=args.max_concurrent,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        include_judge=not args.no_judge,
    )


if __name__ == "__main__":
    main()
