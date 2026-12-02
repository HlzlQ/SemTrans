"""
SemTrans: Execution-Aware Code Translation with Structured Reasoning and
Iterative Self-Training.

A three-stage framework for LLM-based code translation:

1. **Stage I** -- execution-semantics warm-up (multi-task fine-tuning on PyX).
2. **Stage II** -- structured reasoning interface (R_exec -> R_plan -> Java/C++).
3. **Stage III** -- self-training with execution feedback.

Typical usage::

    from semtrans import ExecutionSemanticsWarmup, StructuredReasoning, SelfTraining
"""

__version__ = "1.0.0"
__author__ = "Qi Han, Yan Guang, Hui Shu, Fei Kang"

from semtrans.stages.stage1_warmup import ExecutionSemanticsWarmup
from semtrans.stages.stage2_reasoning import (
    StructuredReasoning,
    is_complete_reasoning,
    parse_structured_output,
)
from semtrans.stages.stage2_cpp import CppStructuredReasoning
from semtrans.stages.stage3_selftraining import SelfTraining

__all__ = [
    "ExecutionSemanticsWarmup",
    "StructuredReasoning",
    "CppStructuredReasoning",
    "SelfTraining",
    "parse_structured_output",
    "is_complete_reasoning",
    "__version__",
]
