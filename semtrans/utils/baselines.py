"""
Inference-only Python -> Java/C++ and Java -> Python baselines.

Used for the comparisons the paper reports between direct generation, standard
zero-shot chain-of-thought prompting, and structured reasoning.  All baselines
share the model-loading code with Stage II and are evaluated through the same
test harness, decoding defaults, and post-processing (code-block extraction) as
the proposed method, so the comparison is protocol-fair.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

from semtrans.prompts import (
    CPP_DIRECT_PROMPT,
    JAVA_PYTHON_DIRECT_PROMPT,
    adapt_cpp_target_interface,
    adapt_python_target_interface,
    adapt_target_interface,
    build_cot_translation_prompt,
    build_cpp_cot_translation_prompt,
)

logger = logging.getLogger(__name__)

DIRECT_PROMPT = """Translate the following Python code into Java.

Requirements:
- Put the implementation inside a class named `Solution`.
- Do not add a main method.
- Use only the Java standard library.
- Preserve the algorithm and semantics exactly.

Return only the Java code in a single ```java code block.

Python source code:
```python
{source_code}
```
"""


class DirectTranslator:
    """
    Single-shot Python -> Java/C++ or Java -> Python translator without structured reasoning.

    Example:
        >>> direct = DirectTranslator("Qwen/Qwen2.5-Coder-7B-Instruct")  # doctest: +SKIP
        >>> direct.translate("def add(a,b): return a+b")["target_code"]   # doctest: +SKIP
    """

    #: Prompt template with a ``{source_code}`` placeholder.
    prompt_template = DIRECT_PROMPT

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        temperature: float = 0.0,
        max_model_len: int = 4096,
        target_language: str = "java",
        load_in_4bit: bool = False,
    ):
        """
        Args:
            model_path: Checkpoint or model id.
            device: Torch device; defaults to CUDA when available.
            temperature: Sampling temperature (0 = greedy).
            max_model_len: Context window used to clamp prompt + generation.
            target_language: ``java`` or ``cpp``.
        """
        from semtrans.utils.model_utils import (
            has_chat_template,
            load_model,
            load_tokenizer,
            resolve_device,
            resolve_dtype,
        )

        self.model_path = model_path
        self.device = resolve_device(device)
        self.temperature = temperature
        self.max_model_len = max_model_len
        self.target_language = target_language.lower()
        self.load_in_4bit = load_in_4bit
        if self.target_language not in ("java", "cpp", "python"):
            raise ValueError(f"unsupported target language: {target_language}")
        self.prompt_template = {
            "java": DIRECT_PROMPT,
            "cpp": CPP_DIRECT_PROMPT,
            "python": JAVA_PYTHON_DIRECT_PROMPT,
        }[self.target_language]
        if "gpt-oss" in model_path.lower():
            self.chat_template_kwargs = {"reasoning_effort": "low"}
        elif "glm-4.7-flash" in model_path.lower():
            self.chat_template_kwargs = {"enable_thinking": True}
        else:
            self.chat_template_kwargs = {}
        self.tokenizer = load_tokenizer(model_path, padding_side="left")
        self.model = load_model(
            model_path,
            device=self.device,
            dtype=resolve_dtype(None, "cuda" if self.device == "auto" else self.device),
            load_in_4bit=self.load_in_4bit,
        )
        self.input_device = self.model.device if self.device == "auto" or self.load_in_4bit else self.device
        self.use_chat_template = has_chat_template(self.tokenizer)

    def _render(self, source_code: str) -> str:
        """Render the prompt (chat template when available)."""
        adapter = {
            "java": adapt_target_interface,
            "cpp": adapt_cpp_target_interface,
            "python": adapt_python_target_interface,
        }[self.target_language]
        prompt = adapter(
            self.prompt_template,
            getattr(self, "interface_mode", "function"),
            getattr(self, "target_interface", ""),
        ).replace("{source_code}", source_code.strip())
        if self.use_chat_template:
            rendered = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                **self.chat_template_kwargs,
            )
            if "kimi-dev" in self.model_path.lower():
                rendered += "◁think▷\n\n◁/think▷\n"
            elif "glm-4.7-flash" in self.model_path.lower():
                rendered += "</think>\n"
            return rendered
        return prompt

    def translate(
        self, source_code: str, max_new_tokens: int = 1024, prompt_override: Optional[str] = None
    ) -> Dict[str, str]:
        """
        Translate one program.

        Args:
            source_code: Python source code.
            max_new_tokens: Generation budget.

        Returns:
            Dictionary with ``target_code`` and ``full_output``.
        """
        import torch
        from semtrans.utils.cpp_runner import extract_cpp_code
        from semtrans.utils.java_runner import extract_java_code
        from semtrans.utils.model_utils import decode_generated_text

        if self.target_language == "python":
            from semtrans.utils.python_runner import extract_python_code

            extractor = extract_python_code
        else:
            extractor = extract_cpp_code if self.target_language == "cpp" else extract_java_code
        prompt = prompt_override if prompt_override is not None else self._render(source_code)
        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max(64, self.max_model_len - max_new_tokens),
        ).to(self.input_device)
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": self.temperature > 0,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if self.temperature > 0:
            generation_kwargs["temperature"] = self.temperature
        else:
            import copy as _copy

            config = _copy.deepcopy(self.model.generation_config)
            for attribute in ("temperature", "top_p", "top_k"):
                if hasattr(config, attribute):
                    setattr(config, attribute, None)
            generation_kwargs["generation_config"] = config
        with torch.no_grad():
            generated = self.model.generate(**encoded, **generation_kwargs)
        text = decode_generated_text(
            self.tokenizer, generated[0][encoded["input_ids"].shape[1]:]
        )
        return {"target_code": extractor(text), "full_output": text}

    def batch_translate(
        self,
        source_codes: List[str],
        batch_size: int = 1,
        max_length: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """
        Translate several programs.

        The signature mirrors ``StructuredReasoning.batch_translate`` so the
        evaluation driver can swap methods without adapter code.

        Args:
            source_codes: Python programs.
            batch_size: Accepted for interface compatibility; generation is
                sequential.
            max_length: Alias for the generation budget (evaluate.py wording).
            max_new_tokens: Generation budget per program.

        Returns:
            One result dictionary per program.
        """
        del batch_size  # sequential generation; kept for a uniform call signature
        budget = max_new_tokens if max_new_tokens is not None else (max_length or 1024)
        return [self.translate(code, max_new_tokens=budget) for code in source_codes]


class ReflexionTranslator(DirectTranslator):
    """Direct generation followed by at most one execution-feedback repair."""

    def repair(
        self,
        source_code: str,
        current_code: str,
        feedback: str,
        max_new_tokens: int = 1024,
    ) -> Dict[str, str]:
        from semtrans.prompts import build_cpp_repair_prompt

        prompt = build_cpp_repair_prompt(
            source_code,
            current_code,
            feedback,
            interface_mode=getattr(self, "interface_mode", "function"),
            target_interface=getattr(self, "target_interface", ""),
        )
        return self.translate(source_code, max_new_tokens=max_new_tokens, prompt_override=prompt)


class VllmDirectTranslator:
    """Direct C++ translation with vLLM, including multi-GPU tensor parallelism."""

    def __init__(self, model_path: str, max_model_len: int = 4096):
        import importlib
        import os
        from transformers import AutoTokenizer

        LLM = importlib.import_module("vllm").LLM
        self.model_path = model_path
        self.target_language = "cpp"
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        tensor_parallel_size = len([item for item in visible.split(",") if item.strip()]) or 1
        self.llm = LLM(
            model=model_path,
            dtype="bfloat16",
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            gpu_memory_utilization=0.95,
            enforce_eager=True,
        )

    def _render(self, source_code: str) -> str:
        prompt = adapt_cpp_target_interface(
            CPP_DIRECT_PROMPT,
            getattr(self, "interface_mode", "function"),
            getattr(self, "target_interface", ""),
        ).replace("{source_code}", source_code.strip())
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    def batch_translate(
        self,
        source_codes: List[str],
        batch_size: int = 1,
        max_length: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        import importlib
        from semtrans.utils.cpp_runner import extract_cpp_code

        SamplingParams = importlib.import_module("vllm").SamplingParams
        del batch_size
        prompts = [self._render(code) for code in source_codes]
        outputs = self.llm.generate(
            prompts,
            SamplingParams(temperature=0.0, max_tokens=max_length or 1024),
        )
        return [{
            "target_code": extract_cpp_code(item.outputs[0].text),
            "full_output": item.outputs[0].text,
            "prompt_tokens": len(item.prompt_token_ids),
            "completion_tokens": len(item.outputs[0].token_ids),
        } for item in outputs]


class GlmDirectTranslator:
    """Direct C++ translation through the configured Anthropic-compatible GLM API."""

    def __init__(
        self,
        model_path: str,
        temperature: float = 0.0,
        settings_path: str = os.path.expanduser("~/.claude/settings.json"),
    ):
        from pathlib import Path
        from scripts.build_d2_cpp_tests import _glm_client

        self.client, _ = _glm_client(Path(settings_path))
        self.model_path = model_path
        self.temperature = temperature
        self.target_language = "cpp"
        self.tokenizer = None

    def _render(self, source_code: str) -> str:
        return adapt_cpp_target_interface(
            CPP_DIRECT_PROMPT,
            getattr(self, "interface_mode", "function"),
            getattr(self, "target_interface", ""),
        ).replace("{source_code}", source_code.strip())

    def batch_translate(
        self,
        source_codes: List[str],
        batch_size: int = 1,
        max_length: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        from scripts.build_d2_cpp_tests import _response_text
        from semtrans.utils.cpp_runner import extract_cpp_code

        del batch_size
        results = []
        for source_code in source_codes:
            response = self.client.messages.create(
                model=self.model_path,
                max_tokens=max_length or 1024,
                temperature=self.temperature,
                messages=[{"role": "user", "content": self._render(source_code)}],
            )
            text = _response_text(response)
            usage = getattr(response, "usage", None)
            results.append({
                "target_code": extract_cpp_code(text),
                "full_output": text,
                "prompt_tokens": int(getattr(usage, "input_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage, "output_tokens", 0) or 0),
            })
        return results


class CoTTranslator(DirectTranslator):
    """
    Zero-shot chain-of-thought translation baseline (Stage II ablation).

    The model reasons freely ("think step by step") before emitting code,
    without the verifiable three-step structure of Stage II.  Extraction of the
    final program uses the same code-block post-processing as every other
    method.
    """

    def _render(self, source_code: str) -> str:
        """Render the CoT prompt (chat template when available)."""
        builder = (
            build_cpp_cot_translation_prompt
            if self.target_language == "cpp"
            else build_cot_translation_prompt
        )
        prompt = builder(
            source_code,
            interface_mode=getattr(self, "interface_mode", "function"),
            target_interface=getattr(self, "target_interface", ""),
        )
        if self.use_chat_template:
            rendered = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                **self.chat_template_kwargs,
            )
            if "kimi-dev" in self.model_path.lower():
                rendered += "◁think▷\n\n◁/think▷\n"
            elif "glm-4.7-flash" in self.model_path.lower():
                rendered += "</think>\n"
            return rendered
        return prompt
