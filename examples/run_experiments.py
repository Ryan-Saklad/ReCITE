"""Run batch ReCITE experiments for multiple models and judges.

Edit the lists below to match the models you want to run.
"""

import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from recite.cli import run_benchmark_async, run_evaluate_async
from recite.helpers import get_default_db_path, get_default_correction_model
from tqdm import tqdm


DB_PATH = get_default_db_path()
TASKS = [False, True]
SAMPLE_IDS = None  # e.g., [1, 2, 3]
SKIP_IF_EXISTS = True
RUN_EVALUATIONS = False

# Base model with only a handful of samples in the HF set (skip it).
BASE_MODEL = "Qwen/Qwen2.5-7B"

# Generation models to benchmark (includes models from HF responses).
ALL_BENCHMARK_MODELS = [
    "openai/gpt-5.2",
    "google/gemini-3-pro-preview",
    "anthropic/claude-opus-4.5",
    "deepseek/deepseek-v3.2",
    "deepseek/deepseek-r1",
    "openai/o3-mini",
    "google/gemini-3-flash-preview",
    "z-ai/glm-4.7",
    "moonshotai/kimi-k2-thinking",
    "meta-llama/llama-3.1-8b-instruct",
    "qwen/qwq-32b",
    "qwen/qwen2.5-32b-instruct",
    "Qwen/Qwen2.5-7B",
]
BENCHMARK_MODELS = [model for model in ALL_BENCHMARK_MODELS if model != BASE_MODEL]

# Fine-grained LLM judge models (four calls per response)
FINE_GRAINED_JUDGES = [
    # "deepseek/deepseek-r1",
]

# Conservative defaults to reduce throttling; raise cautiously if your limits allow.
MAX_CONCURRENT_BENCHMARK = 20
MAX_CONCURRENT_EVAL = 20
MAX_TOKENS = 100000
CORRECTION_MODEL = get_default_correction_model()

# Per-model concurrency to avoid upstream rate limits.
MAX_CONCURRENT_BY_MODEL = {
    "z-ai/glm-4.7": 10,
}

# Per-model max tokens tuned to stay below context limits given the largest prompts.
MAX_TOKENS_BY_MODEL = {
    "deepseek/deepseek-v3.2": 110000,
    "google/gemini-3-flash-preview": 65500,
    "z-ai/glm-4.7": 150000,
    "moonshotai/kimi-k2-thinking": 210000,
}

# Optional per-model OpenRouter extra body payloads for "highest thinking".
EXTRA_BODY_BY_MODEL = {
    "openai/gpt-5.2": {"reasoning": {"effort": "xhigh"}},
    # Gemini thinking models support reasoning.max_tokens (see OpenRouter reasoning tokens docs).
    "google/gemini-3-pro-preview": {"reasoning": {"max_tokens": 64000}},
    "google/gemini-3-flash-preview": {"reasoning": {"max_tokens": 64000}},
    # Anthropic reasoning is capped at 32k tokens; keep room for final output if routed to 32k providers.
    "anthropic/claude-opus-4.5": {"reasoning": {"max_tokens": 32000}, "verbosity": "high"},
    # DeepSeek supports toggling reasoning mode.
    "deepseek/deepseek-v3.2": {"reasoning": {"enabled": True}},
    "deepseek/deepseek-r1": {"reasoning": {"enabled": True}},
    # GLM-4.7 supports reasoning tokens, but no documented max_tokens knob yet.
    "z-ai/glm-4.7": {"reasoning": {"enabled": True}},
    "moonshotai/kimi-k2-thinking": {"reasoning": {"enabled": True}},
}


def _task_type(with_nodes: bool) -> str:
    return "causal_graph_generation_with_node_names" if with_nodes else "causal_graph_generation"

def _extra_body_for_model(model: str) -> dict | None:
    return EXTRA_BODY_BY_MODEL.get(model)


def _max_tokens_for_model(model: str) -> int:
    return MAX_TOKENS_BY_MODEL.get(model, MAX_TOKENS)

def _max_concurrent_for_model(model: str) -> int:
    return MAX_CONCURRENT_BY_MODEL.get(model, MAX_CONCURRENT_BENCHMARK)


async def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)
    if not os.getenv("OPENROUTER_API_KEY"):
        raise ValueError("OPENROUTER_API_KEY not found in environment variables")

    async def run_benchmark_task(model: str, with_nodes: bool) -> bool:
        extra_body = _extra_body_for_model(model)
        try:
            await run_benchmark_async(
                model=model,
                db_path=DB_PATH,
                provide_node_names=with_nodes,
                correction_model=CORRECTION_MODEL,
                sample_ids=SAMPLE_IDS,
                max_concurrent=_max_concurrent_for_model(model),
                skip_if_exists=SKIP_IF_EXISTS,
                max_tokens=_max_tokens_for_model(model),
                extra_body=extra_body,
            )
        except Exception as exc:
            mode = "with nodes" if with_nodes else "no nodes"
            print(f"Benchmark run failed for {model} ({mode}): {exc}")
            return False
        return True

    total_runs = len(TASKS) * len(BENCHMARK_MODELS)
    with tqdm(total=total_runs, desc="Benchmark runs") as pbar:
        tasks = [
            asyncio.create_task(run_benchmark_task(model, with_nodes))
            for with_nodes in TASKS
            for model in BENCHMARK_MODELS
        ]
        for coro in asyncio.as_completed(tasks):
            await coro
            pbar.update(1)

    if RUN_EVALUATIONS:
        total_evals = len(TASKS) * len(FINE_GRAINED_JUDGES)
        with tqdm(total=total_evals, desc="Evaluation runs") as pbar:
            for with_nodes in TASKS:
                task_type = _task_type(with_nodes)
                for model in FINE_GRAINED_JUDGES:
                    extra_body = _extra_body_for_model(model)
                    await run_evaluate_async(
                        model=model,
                        db_path=DB_PATH,
                        task_type=task_type,
                        max_concurrent=MAX_CONCURRENT_EVAL,
                        skip_if_exists=SKIP_IF_EXISTS,
                        extra_body=extra_body,
                    )
                    pbar.update(1)


if __name__ == "__main__":
    asyncio.run(main())
