"""Static published results for reproducibility."""

from __future__ import annotations

from typing import NamedTuple


class Coverage(NamedTuple):
    """Article IDs in the released files. Empty predictions are scored."""

    missing: tuple[int, ...] = ()
    unparseable: tuple[int, ...] = ()
    empty: tuple[int, ...] = ()

    def counts(self) -> dict[str, int]:
        return {
            "total": ARTICLE_COUNT,
            "missing": len(self.missing),
            "unparseable": len(self.unparseable),
            "empty": len(self.empty),
        }


# Coverage of the ACL release, checked against the response IDs and graphs.
# A model without an entry has a nonempty prediction for every article.
ARTICLE_COUNT = 292
_QWEN = "qwen/qwen2.5-32b-instruct"
_LLAMA = "meta-llama/llama-3.1-8b-instruct"
_MISSING = (10, 15, 18, 45, 81, 87, 98, 130, 138, 160, 163, 171, 176, 186, 191, 217, 239, 245, 246, 272, 287)
STANDARD_COVERAGE = {
    _QWEN: Coverage(missing=_MISSING),
    _LLAMA: Coverage(empty=(168,)),
}
NAMED_COVERAGE = {
    _QWEN: Coverage(missing=tuple(sorted((*_MISSING, 231))), empty=(32, 214)),
    _LLAMA: Coverage(empty=(10, 77, 138, 146, 162, 203, 253, 272)),
    "moonshotai/kimi-k2-thinking": Coverage(empty=(35, 116, 149)),
}


PUBLISHED_FINE_GRAINED = {
    "anthropic/claude-opus-4.5": {
        "node_precision": (0.972, 0.055),
        "node_recall": (0.571, 0.215),
        "edge_precision": (0.853, 0.154),
        "edge_recall": (0.305, 0.208),
        "f1": (0.535, 0.202),
        "shd": (47.0, 36.5),
        "normalized_shd": (0.108, 0.091),
    },
    "openai/gpt-5.2": {
        "node_precision": (0.960, 0.070),
        "node_recall": (0.524, 0.214),
        "edge_precision": (0.804, 0.160),
        "edge_recall": (0.309, 0.205),
        "f1": (0.510, 0.201),
        "shd": (58.5, 45.1),
        "normalized_shd": (0.130, 0.094),
    },
    "google/gemini-3-pro-preview": {
        "node_precision": (0.980, 0.050),
        "node_recall": (0.527, 0.232),
        "edge_precision": (0.865, 0.152),
        "edge_recall": (0.281, 0.215),
        "f1": (0.501, 0.221),
        "shd": (48.3, 37.2),
        "normalized_shd": (0.114, 0.101),
    },
    "z-ai/glm-4.7": {
        "node_precision": (0.970, 0.085),
        "node_recall": (0.524, 0.226),
        "edge_precision": (0.808, 0.169),
        "edge_recall": (0.274, 0.199),
        "f1": (0.493, 0.210),
        "shd": (50.8, 37.8),
        "normalized_shd": (0.116, 0.089),
    },
    "moonshotai/kimi-k2-thinking": {
        "node_precision": (0.950, 0.079),
        "node_recall": (0.508, 0.221),
        "edge_precision": (0.778, 0.177),
        "edge_recall": (0.253, 0.189),
        "f1": (0.471, 0.197),
        "shd": (54.7, 44.6),
        "normalized_shd": (0.126, 0.100),
    },
    "google/gemini-3-flash-preview": {
        "node_precision": (0.962, 0.096),
        "node_recall": (0.501, 0.234),
        "edge_precision": (0.818, 0.164),
        "edge_recall": (0.255, 0.210),
        "f1": (0.469, 0.218),
        "shd": (50.2, 36.4),
        "normalized_shd": (0.119, 0.098),
    },
    "deepseek/deepseek-r1": {
        "node_precision": (0.955, 0.086),
        "node_recall": (0.504, 0.204),
        "edge_precision": (0.773, 0.181),
        "edge_recall": (0.231, 0.182),
        "f1": (0.460, 0.186),
        "shd": (50.9, 36.0),
        "normalized_shd": (0.122, 0.100),
    },
    "qwen/qwq-32b": {
        "node_precision": (0.944, 0.088),
        "node_recall": (0.481, 0.209),
        "edge_precision": (0.730, 0.221),
        "edge_recall": (0.209, 0.167),
        "f1": (0.432, 0.183),
        "shd": (51.0, 37.1),
        "normalized_shd": (0.117, 0.090),
    },
    "qwen/qwen2.5-32b-instruct": {
        "node_precision": (0.925, 0.109),
        "node_recall": (0.431, 0.219),
        "edge_precision": (0.686, 0.222),
        "edge_recall": (0.180, 0.161),
        "f1": (0.386, 0.192),
        "shd": (49.9, 31.6),
        "normalized_shd": (0.107, 0.085),
    },
    "meta-llama/llama-3.1-8b-instruct": {
        "node_precision": (0.916, 0.156),
        "node_recall": (0.341, 0.205),
        "edge_precision": (0.615, 0.256),
        "edge_recall": (0.111, 0.130),
        "f1": (0.295, 0.171),
        "shd": (51.8, 30.9),
        "normalized_shd": (0.103, 0.080),
    },
}

PUBLISHED_NAME_ASSISTED = {
    "anthropic/claude-opus-4.5": {"edge_precision": 0.582, "edge_recall": 0.536, "f1": 0.551, "shd": 35.6},
    "google/gemini-3-pro-preview": {"edge_precision": 0.567, "edge_recall": 0.531, "f1": 0.538, "shd": 35.8},
    "google/gemini-3-flash-preview": {"edge_precision": 0.552, "edge_recall": 0.526, "f1": 0.528, "shd": 37.8},
    "openai/gpt-5.2": {"edge_precision": 0.537, "edge_recall": 0.521, "f1": 0.520, "shd": 42.6},
    "moonshotai/kimi-k2-thinking": {"edge_precision": 0.515, "edge_recall": 0.513, "f1": 0.505, "shd": 45.2},
    "z-ai/glm-4.7": {"edge_precision": 0.517, "edge_recall": 0.514, "f1": 0.505, "shd": 41.0},
    "deepseek/deepseek-r1": {"edge_precision": 0.513, "edge_recall": 0.512, "f1": 0.502, "shd": 40.6},
    "qwen/qwq-32b": {"edge_precision": 0.483, "edge_recall": 0.501, "f1": 0.481, "shd": 41.0},
    "qwen/qwen2.5-32b-instruct": {"edge_precision": 0.290, "edge_recall": 0.435, "f1": 0.332, "shd": 51.0},
    "meta-llama/llama-3.1-8b-instruct": {"edge_precision": 0.218, "edge_recall": 0.409, "f1": 0.266, "shd": 62.9},
}
