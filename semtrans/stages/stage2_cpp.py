"""C++ variant of the Stage II structured-reasoning translator."""

from __future__ import annotations

from typing import Dict

from semtrans.prompts import build_cpp_translation_prompt
from semtrans.stages.stage2_reasoning import StructuredReasoning, parse_structured_output
from semtrans.utils.cpp_runner import extract_cpp_code


class CppStructuredReasoning(StructuredReasoning):
    """Reuse Stage II generation with a C++ prompt and code extractor."""

    def render_prompt(self, source_code: str) -> str:
        prompt = build_cpp_translation_prompt(
            source_code,
            getattr(self, "target_interface", ""),
            interface_mode=getattr(self, "interface_mode", "function"),
        )
        if self.use_chat_template:
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    def parse_output(self, output: str) -> Dict[str, str]:
        return parse_structured_output(output, code_extractor=extract_cpp_code)
