"""
Utility modules for SemTrans: data handling, Java/C++ verification, evaluation
and benchmark harnesses.
"""

from semtrans.utils.config import (
    get,
    load_config,
    require_data_path,
    resolve_data_path,
    training_section,
)
from semtrans.utils.data_utils import (
    CodeEmbedder,
    DataCollatorForCausalLM,
    build_stage1_samples,
    build_function_name_blacklist,
    decontaminate_dataset,
    filter_by_embedding,
    filter_by_minhash,
    filter_by_test_coverage,
    get_pyx_task_type,
    load_pyx_dataset,
    load_translation_dataset,
    make_lm_dataset,
    normalize_translation_task,
    render_prompt,
    sample_pyx_records,
    run_decontamination,
    save_results,
    split_dataset,
    summarize_samples,
    tokenize_prompt_completion,
    validate_pyx_record,
)
from semtrans.utils.evaluation import (
    calculate_metrics,
    compute_pass_at_k,
    evaluate_translation,
    pass_at_1,
    print_evaluation_report,
    run_tests,
    verify_java_prediction,
    verify_cpp_prediction,
)
from semtrans.utils.java_runner import (
    JavaTestResult,
    extract_java_code,
    generate_test_main,
    java_available,
    prepare_solution_source,
    run_java_main_test,
    run_java_tests,
)
from semtrans.utils.task_pool import build_task_pool, load_d2_records

__all__ = [
    # config
    "load_config",
    "get",
    "resolve_data_path",
    "require_data_path",
    "training_section",
    # data
    "load_pyx_dataset",
    "load_translation_dataset",
    "normalize_translation_task",
    "save_results",
    "build_stage1_samples",
    "get_pyx_task_type",
    "validate_pyx_record",
    "summarize_samples",
    "sample_pyx_records",
    "filter_by_test_coverage",
    "build_function_name_blacklist",
    "filter_by_minhash",
    "filter_by_embedding",
    "decontaminate_dataset",
    "run_decontamination",
    "split_dataset",
    "CodeEmbedder",
    "render_prompt",
    "tokenize_prompt_completion",
    "make_lm_dataset",
    "DataCollatorForCausalLM",
    # java
    "run_java_tests",
    "run_java_main_test",
    "java_available",
    "extract_java_code",
    "prepare_solution_source",
    "generate_test_main",
    "JavaTestResult",
    # evaluation
    "compute_pass_at_k",
    "pass_at_1",
    "evaluate_translation",
    "verify_java_prediction",
    "verify_cpp_prediction",
    "run_tests",
    "calculate_metrics",
    "print_evaluation_report",
    # task pool
    "load_d2_records",
    "build_task_pool",
]
