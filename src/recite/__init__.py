"""ReCITE: Real-world CausalIty from Textual Evidence Benchmark."""

__version__ = "0.1.0"

from recite.dataset import (
    load_dataset,
    load_responses,
    load_evaluations,
    load_responses_from_db,
    load_evaluations_from_db,
    get_paper_results,
    export_to_parquet,
    import_hf_to_db,
    ReCITESample,
    ReCITEDataset,
    ModelResponse,
    Evaluation,
)
from recite.helpers import (
    calculate_graph_metrics,
    calculate_full_metrics,
    generate_random_baseline,
    load_prompt,
    create_db,
    nodes_to_node_dict,
    get_model_metrics,
    get_full_model_metrics,
    format_metrics_table,
    get_default_results_source,
    get_default_db_path,
    get_default_judge_model,
    get_default_correction_model,
    get_default_generation_model,
    get_default_output_root,
    get_default_output_dir,
    is_verbose,
)
from recite.benchmark import (
    run_benchmark,
    run_benchmark_for_sample,
    generate_causal_graph,
    correct_causal_graph,
    validate_graph_response,
    process_answer,
)
from recite.evaluator import (
    run_fine_grained_evaluation,
    evaluate_all_responses,
    parse_fine_grained_yaml,
)

__all__ = [
    # Dataset
    "load_dataset",
    "load_responses",
    "load_evaluations",
    "load_responses_from_db",
    "load_evaluations_from_db",
    "get_paper_results",
    "export_to_parquet",
    "import_hf_to_db",
    "get_default_results_source",
    "ReCITESample",
    "ReCITEDataset",
    "ModelResponse",
    "Evaluation",
    # Metrics & Helpers
    "calculate_graph_metrics",
    "calculate_full_metrics",
    "generate_random_baseline",
    "load_prompt",
    "create_db",
    "nodes_to_node_dict",
    "get_model_metrics",
    "get_full_model_metrics",
    "format_metrics_table",
    "get_default_db_path",
    "get_default_judge_model",
    "get_default_correction_model",
    "get_default_generation_model",
    "get_default_output_root",
    "get_default_output_dir",
    "is_verbose",
    # Benchmark
    "run_benchmark",
    "run_benchmark_for_sample",
    "generate_causal_graph",
    "correct_causal_graph",
    "validate_graph_response",
    "process_answer",
    # Evaluation
    "run_fine_grained_evaluation",
    "evaluate_all_responses",
    "parse_fine_grained_yaml",
]
