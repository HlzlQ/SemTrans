"""
Stage II: Structured Reasoning for Translation.

No parameters are updated in this stage: it defines the reasoning *interface*
that Stage III later distils into the model.  A single generation produces

    Step 1 -- R_exec   execution-semantics understanding
    Step 2 -- R_plan   translation planning
    Step 3 -- Y        Java code in a ```java block

The parser here is the single source of truth for that format: Stage III builds
its supervised targets with :func:`semtrans.prompts.format_reasoning_target`,
which emits exactly the strings this parser consumes, so training and inference
cannot drift apart.
"""

from __future__ import annotations

import logging
import re
from typing import Callable, Dict, List, Optional

import torch

from semtrans.prompts import build_translation_prompt
from semtrans.utils.java_runner import extract_java_code
from semtrans.utils.model_utils import (
    decode_generated_text,
    has_chat_template,
    load_model,
    load_tokenizer,
    resolve_device,
    resolve_dtype,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StructuredReasoning:
    """
    Stage II: three-step structured-reasoning translator.

    Example:
        >>> translator = StructuredReasoning("models/stage1")           # doctest: +SKIP
        >>> out = translator.translate("def add(a, b): return a + b")   # doctest: +SKIP
        >>> sorted(out)                                                 # doctest: +SKIP
        ['full_output', 'r_exec', 'r_plan', 'target_code']
    """

    #: Retained for compatibility; the canonical template lives in
    #: :mod:`semtrans.prompts`.
    TRANSLATION_PROMPT = None

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        temperature: float = 0.2,
        dtype: Optional[str] = None,
        max_model_len: int = 4096,
        use_chat_template: Optional[bool] = None,
    ):
        """
        Args:
            model_path: Checkpoint produced by Stage I (or the base model).
            device: Torch device; defaults to CUDA when available.
            temperature: Default sampling temperature (0 disables sampling).
            dtype: Torch dtype name; defaults to bf16 on CUDA, fp32 on CPU.
            max_model_len: Context window used to clamp prompt + generation.
            use_chat_template: Override chat-template detection.
        """
        self.model_path = model_path
        self.device = resolve_device(device)
        self.temperature = temperature
        self.max_model_len = max_model_len

        logger.info("Loading Stage II model from %s on %s", model_path, self.device)
        self.tokenizer = load_tokenizer(model_path, padding_side="left")
        self.model = load_model(
            model_path, device=self.device, dtype=resolve_dtype(dtype, self.device)
        )
        if use_chat_template is None:
            use_chat_template = has_chat_template(self.tokenizer)
        self.use_chat_template = use_chat_template
        logger.info("Chat template enabled: %s", self.use_chat_template)

    # ------------------------------------------------------------------
    # Prompt handling
    # ------------------------------------------------------------------
    def render_prompt(self, source_code: str) -> str:
        """
        Build the model input for a source program.

        Args:
            source_code: Python source code.

        Returns:
            The prompt, wrapped in the chat template when available.
        """
        prompt = build_translation_prompt(
            source_code,
            interface_mode=getattr(self, "interface_mode", "function"),
            target_interface=getattr(self, "target_interface", ""),
        )
        if self.use_chat_template:
            messages = [{"role": "user", "content": prompt}]
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return prompt

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def translate(
        self,
        source_code: str,
        max_length: int = 2048,
        return_reasoning: bool = True,
        temperature: Optional[float] = None,
        do_sample: Optional[bool] = None,
        num_return_sequences: int = 1,
    ) -> Dict[str, str]:
        """
        Translate one Python program into Java with structured reasoning.

        Args:
            source_code: Python source code.
            max_length: Maximum number of *new* tokens to generate.
            return_reasoning: When False, only the raw output is returned.
            temperature: Override the instance temperature for this call.
            do_sample: Force sampling on/off; defaults to ``temperature > 0``.
            num_return_sequences: Number of independent samples (>= 1).

        Returns:
            Dictionary with ``full_output``, ``r_exec``, ``r_plan`` and
            ``target_code``.  With ``num_return_sequences > 1`` the dictionary
            additionally contains ``samples``, a list of per-sample results.
        """
        results = self._generate(
            [source_code],
            max_length=max_length,
            temperature=temperature,
            do_sample=do_sample,
            num_return_sequences=num_return_sequences,
        )
        first = results[0]
        if num_return_sequences > 1:
            first = dict(first)
            first["samples"] = results
        return first if return_reasoning else {"full_output": first["full_output"],
                                              "r_exec": "", "r_plan": "", "target_code": ""}

    def _generate(
        self,
        source_codes: List[str],
        max_length: int = 2048,
        temperature: Optional[float] = None,
        do_sample: Optional[bool] = None,
        num_return_sequences: int = 1,
        batch_size: int = 1,
    ) -> List[Dict[str, str]]:
        """
        Generate structured outputs for several programs.

        Args:
            source_codes: Python programs.
            max_length: Maximum number of new tokens per sequence.
            temperature: Sampling temperature; defaults to the instance value.
            do_sample: Sampling flag; defaults to ``temperature > 0``.
            num_return_sequences: Samples per program.
            batch_size: Number of programs per forward pass.

        Returns:
            One parsed result dictionary per input program.
        """
        temperature = self.temperature if temperature is None else temperature
        if do_sample is None:
            do_sample = temperature is not None and temperature > 0

        outputs: List[Dict[str, str]] = []
        for start in range(0, len(source_codes), batch_size):
            chunk = source_codes[start:start + batch_size]
            prompts = [self.render_prompt(code) for code in chunk]
            encoded = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max(64, self.max_model_len - max_length),
            ).to(self.device)

            generation_kwargs = {
                "max_new_tokens": max_length,
                "do_sample": bool(do_sample),
                "num_return_sequences": num_return_sequences,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if do_sample:
                generation_kwargs["temperature"] = float(temperature)
                generation_kwargs["top_p"] = 0.95

            with torch.no_grad():
                generated = self.model.generate(
                    **encoded, **generation_kwargs, **self._generation_config(do_sample)
                )

            prompt_width = encoded["input_ids"].shape[1]
            for index in range(len(chunk)):
                decoded_samples = []
                for sample_index in range(num_return_sequences):
                    sequence = generated[index * num_return_sequences + sample_index]
                    new_tokens = sequence[prompt_width:]
                    text = decode_generated_text(self.tokenizer, new_tokens)
                    decoded_samples.append(self.parse_output(text))
                result = decoded_samples[0]
                if num_return_sequences > 1:
                    result = dict(result)
                    result["samples"] = decoded_samples
                outputs.append(result)
        return outputs

    def batch_translate(
        self,
        source_codes: List[str],
        batch_size: int = 4,
        max_length: int = 2048,
        num_return_sequences: int = 1,
        temperature: Optional[float] = None,
    ) -> List[Dict[str, str]]:
        """
        Translate several programs, batching the forward passes.

        Args:
            source_codes: Python programs.
            batch_size: Programs per forward pass.
            max_length: Maximum number of new tokens.
            num_return_sequences: Samples per program.
            temperature: Sampling temperature override.

        Returns:
            One parsed result per program.
        """
        results: List[Dict[str, str]] = []
        for start in range(0, len(source_codes), batch_size):
            chunk = list(source_codes[start:start + batch_size])
            logger.info(
                "Translating batch %d/%d",
                start // batch_size + 1,
                (len(source_codes) + batch_size - 1) // batch_size,
            )
            results.extend(
                self._generate(
                    chunk,
                    max_length=max_length,
                    temperature=temperature,
                    num_return_sequences=num_return_sequences,
                )
            )
        return results

    def _generation_config(self, do_sample: bool) -> Dict:
        """
        Build a ``generation_config`` that silences irrelevant sampling warnings.

        Under greedy decoding the checkpoint's ``generation_config`` may still
        carry ``temperature``/``top_p``/``top_k``; transformers warns about them
        even though they are ignored.  Removing them keeps logs clean without
        changing the decoding behaviour.

        Args:
            do_sample: Whether sampling is enabled for this call.

        Returns:
            Keyword arguments to pass to ``generate``.
        """
        import copy as _copy

        config = _copy.deepcopy(self.model.generation_config)
        if not do_sample:
            for attribute in ("temperature", "top_p", "top_k"):
                if hasattr(config, attribute):
                    setattr(config, attribute, None)
        return {"generation_config": config}

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------
    def parse_output(self, output: str) -> Dict[str, str]:
        """
        Parse a raw completion into the three reasoning components.

        The parser tolerates leading chat-template leftovers, alternative step
        headers (``Step 1:``, ``**Step 1**``) and missing code fences.

        Args:
            output: Raw model text (prompt excluded).

        Returns:
            Dictionary with ``full_output``, ``r_exec``, ``r_plan``,
            ``target_code``.
        """
        return parse_structured_output(output)

    def _parse_structured_output(self, output: str) -> Dict[str, str]:
        """
        Backwards-compatible alias of :meth:`parse_output`.

        Args:
            output: Raw model text.

        Returns:
            Parsed components.
        """
        return parse_structured_output(output)


# Headers are matched at line starts (allowing markdown emphasis / list bullets)
# so that prose such as "step 1 of the algorithm" inside a reasoning body is not
# mistaken for a new step.  ``re.MULTILINE`` is required for ``^`` to anchor.
_STEP1_PATTERN = re.compile(
    r"^[\s>*#_`-]*step\s*1\b[^\n]*", re.IGNORECASE | re.MULTILINE
)
_STEP2_PATTERN = re.compile(
    r"^[\s>*#_`-]*step\s*2\b[^\n]*", re.IGNORECASE | re.MULTILINE
)
_STEP3_PATTERN = re.compile(
    r"^[\s>*#_`-]*step\s*3\b[^\n]*", re.IGNORECASE | re.MULTILINE
)


def _strip_header(block: str, keep_first_line: bool = False) -> str:
    """
    Drop the step header line from a reasoning block.

    Args:
        block: Text starting at the step header.
        keep_first_line: Keep the header line itself (used for the code step,
            where the header may run into the declaration on the same line).

    Returns:
        The block without its first line, or the first line alone when the block
        is a single line and ``keep_first_line`` is False.
    """
    lines = block.strip().splitlines()
    if not lines:
        return ""
    if keep_first_line:
        return block.strip()
    return "\n".join(lines[1:]).strip() if len(lines) > 1 else ""


def _find_step(text: str, pattern: re.Pattern) -> int:
    """Return the index of the first header match, or -1."""
    match = pattern.search(text)
    return match.start() if match else -1


def parse_structured_output(
    output: str, code_extractor: Callable[[str], str] = extract_java_code
) -> Dict[str, str]:
    """
    Extract ``R_exec``, ``R_plan`` and target code from a completion.

    Args:
        output: Raw model text.
        code_extractor: Language-specific fenced-code extractor. The default
            preserves the original Java parsing behavior.

    Returns:
        Dictionary with ``full_output``, ``r_exec``, ``r_plan``,
        ``target_code``.
    """
    text = output or ""
    result = {"full_output": text, "r_exec": "", "r_plan": "", "target_code": ""}

    start1 = _find_step(text, _STEP1_PATTERN)
    start2 = _find_step(text, _STEP2_PATTERN)
    start3 = _find_step(text, _STEP3_PATTERN)

    if start1 != -1:
        end = start2 if start2 != -1 else (start3 if start3 != -1 else len(text))
        result["r_exec"] = _strip_header(text[start1:end])
    if start2 != -1:
        end = start3 if start3 != -1 else len(text)
        result["r_plan"] = _strip_header(text[start2:end])
    if start3 != -1:
        step3_body = _strip_header(text[start3:], keep_first_line=True)
        result["target_code"] = code_extractor(step3_body)
    else:
        fenced = code_extractor(text)
        if "class " in fenced:
            result["target_code"] = fenced
    return result


def is_complete_reasoning(parsed: Dict[str, str]) -> bool:
    """
    Check that a parsed output contains all three reasoning components.

    Args:
        parsed: Output of :func:`parse_structured_output`.

    Returns:
        True when ``r_exec``, ``r_plan`` and ``target_code`` are all non-empty.
    """
    return all(parsed.get(key, "").strip() for key in ("r_exec", "r_plan", "target_code"))
