"""Load comparable judge scores for a single generation task."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing

import yaml

from recite.dataset import _get_overall_scores

# Multiple answers to the same article can have different judges.
JudgeScores = dict[tuple[str, int, int], dict[str, float]]


def load_judge_scores(db_path: str, task_type: str) -> JudgeScores:
    """Group by generation model, sample and response within the requested task."""
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    scores: JudgeScores = {}
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT r.model, r.sample_id, r.id, e.evaluator_type, e.evaluation_answer
            FROM benchmark_evaluations e
            JOIN benchmark_responses r ON e.response_id = r.id
            WHERE r.task_type = ? AND e.evaluator_type GLOB 'fine_grained_?*'
            """,
            (task_type,),
        )
        for model, sample_id, response_id, evaluator, answer in rows:
            if not answer:
                continue
            match = re.search(r"```yaml\s*(.*?)\s*```", answer, re.DOTALL)
            try:
                labels = yaml.load(match[1] if match else answer, Loader=loader)
                if not isinstance(labels, dict) or not labels:
                    continue
                f1 = _get_overall_scores(labels)["overall_f1"]
            except (yaml.YAMLError, TypeError, ValueError, AttributeError, KeyError):
                continue

            judge = evaluator.removeprefix("fine_grained_")
            answer_scores = scores.setdefault((model, sample_id, response_id), {})
            if judge in answer_scores:
                raise ValueError(f"Multiple judgments by {judge} for response {response_id}")
            answer_scores[judge] = f1
    return scores
