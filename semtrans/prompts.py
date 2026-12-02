"""
Prompt templates shared by all three SemTrans stages.

The intent / forward / backward templates follow the multi-task formulation of
SemCoder (``InitialSubmission/SemCoder/src/prompts.py``) so that Stage I sees a
prompt distribution close to the one used to build PyX.  The translation
templates define the Stage II reasoning interface, and are also used verbatim
when constructing Stage III training samples, which keeps the training targets
and :meth:`StructuredReasoning._parse_structured_output` strictly consistent.
"""

from typing import Dict, List

# ---------------------------------------------------------------------------
# Stage I: execution-semantics warm-up
# ---------------------------------------------------------------------------

#: Task 1 -- intent alignment (NL -> Python code).
NL2CODE_PROMPT = """You are an exceptionally intelligent coding assistant that consistently delivers accurate and reliable code according to the problem description.

[Problem]
{instruction}

[Solution]
"""

#: Task 2 -- forward execution simulation (code + input -> monologue + output).
EXEC_O_PROMPT = """Simulate the Execution: You are given a Python function and an assertion containing a function input. Complete the assertion containing the execution output corresponding to the given input in [ANSWER] and [/ANSWER] tags, and describe the step-by-step execution in [MONOLOGUE] and [/MONOLOGUE] tags.

{instruction}

[MONOLOGUE]
"""

#: Task 3 -- backward abstraction reasoning (code + output -> monologue + input).
EXEC_I_PROMPT = """Deduce the Semantic Constraints: You are given a Python program and its expected output. Find one input such that executing the program with the input leads to the given output. Complete the assertion with one such input in between [ANSWER] and [/ANSWER] tags, and explain the reasoning in [MONOLOGUE] and [/MONOLOGUE] tags.

{instruction}

[MONOLOGUE]
"""

#: Epilogue of the forward/backward completions, which close the monologue block
#: before emitting the answer.  Used to re-open the block when the prompt has
#: already emitted the ``[MONOLOGUE]`` header.
MONOLOGUE_EPILOGUE = "[/MONOLOGUE]\n[ANSWER]\n"

TASK_INTENT = "intent"
TASK_FORWARD = "forward"
TASK_BACKWARD = "backward"

TASK_TYPES: List[str] = [TASK_INTENT, TASK_FORWARD, TASK_BACKWARD]

#: Mapping from PyX field carrying the instruction to the task it defines.
PYX_FIELD_TO_TASK: Dict[str, str] = {
    "nl": TASK_INTENT,
    "fwd_mnl": TASK_FORWARD,
    "bwd_mnl": TASK_BACKWARD,
}


def format_stage1_prompt(task_type: str, instruction: str) -> str:
    """
    Build the user-side instruction for one Stage I task.

    Args:
        task_type: One of ``intent``, ``forward``, ``backward``.
        instruction: The raw PyX field (``nl``, ``fwd_mnl`` or ``bwd_mnl``).

    Returns:
        The prompt text, terminated with the opening tag the model must continue.

    Raises:
        ValueError: If ``task_type`` is unknown.
    """
    if task_type == TASK_INTENT:
        return NL2CODE_PROMPT.format(instruction=instruction)
    if task_type == TASK_FORWARD:
        return EXEC_O_PROMPT.format(instruction=instruction)
    if task_type == TASK_BACKWARD:
        return EXEC_I_PROMPT.format(instruction=instruction)
    raise ValueError(f"unknown Stage I task type: {task_type!r}")


# ---------------------------------------------------------------------------
# Stage II / III: structured reasoning translation
# ---------------------------------------------------------------------------

#: The Stage II translation prompt.  ``{source_code}`` is substituted last so the
#: model continues directly with ``Step 1``.
TRANSLATION_PROMPT = """Please translate the following Python code into Java.

Your goal is to produce Java code that is semantically equivalent to the original Python program.

Constraints:
- Do NOT add a main method.
- Put the Java implementation inside a class named `Solution`.
- Preserve the original algorithm and semantics.
- Use only the Java standard library.
- Read inputs from the method parameters and return the result; do not read from stdin.
- Do not print anything unless the Python code itself prints.

Perform structured reasoning in exactly three steps before writing code:

Step 1 - Execution Semantics Understanding (R_exec)
Analyze how the Python program behaves during execution: overall purpose, control-flow structure (loops, conditionals), roles and type evolution of key variables, important intermediate states, and outputs.

Step 2 - Translation Planning (R_plan)
Explain how the Python program should be implemented in Java: type mapping (dynamic to static), data structure mapping, API mapping (Python libraries to Java equivalents), control-flow transformation, and language-specific pitfalls that must be handled.

Step 3 - Java Code
Generate the final Java implementation inside a ```java code block, containing only the `Solution` class and no main method.

Python source code:
```python
{source_code}
```

Response format (follow it exactly):
Step 1 - Execution Semantics Understanding (R_exec)
<your analysis>

Step 2 - Translation Planning (R_plan)
<your plan>

Step 3 - Java Code
```java
class Solution {
    // implementation
}
```
"""

#: Prompt used for error-feedback-driven repair (Stage III).
REPAIR_PROMPT = """The following Java translation of a Python program failed verification. Fix it while preserving the intended interfaces and structure, and change only what is necessary.

Python source code:
```python
{source_code}
```

Current Java code:
```java
{java_code}
```

Verification feedback:
{feedback}

Produce the corrected Java code inside a single ```java code block. Do not call any tools and do not add a main method. Include the `Solution` class.
"""

#: Prompt used for rationale reconstruction of hard samples (Stage III).
RATIONALE_RECONSTRUCTION_PROMPT = """A Python program and its *verified* correct Java translation are given below. Write the reasoning that leads from the Python program to this Java implementation.

Step 1 - Execution Semantics Understanding (R_exec)
Describe how the Python program behaves during execution: purpose, control flow, variable roles and types, intermediate states, and output.

Step 2 - Translation Planning (R_plan)
Describe how to implement that behaviour in Java: type mapping, data structures, APIs, and control-flow translation. Your plan must be consistent with the given Java code.

Python source code:
```python
{source_code}
```

Verified Java code:
```java
{java_code}
```

Response format (follow it exactly):
Step 1 - Execution Semantics Understanding (R_exec)
<your analysis>

Step 2 - Translation Planning (R_plan)
<your plan>
"""

STEP1_HEADER = "Step 1 - Execution Semantics Understanding (R_exec)"
STEP2_HEADER = "Step 2 - Translation Planning (R_plan)"
STEP3_HEADER = "Step 3 - Java Code"

#: Zero-shot chain-of-thought translation prompt (ablation: Stage II replaced
#: by standard CoT).  Unlike :data:`TRANSLATION_PROMPT` it does not prescribe
#: the verifiable three-step structure; the model reasons freely before code.
COT_TRANSLATION_PROMPT = """Please translate the following Python code into Java.

Your goal is to produce Java code that is semantically equivalent to the original Python program.

Constraints:
- Do NOT add a main method.
- Put the Java implementation inside a class named `Solution`.
- Preserve the original algorithm and semantics.
- Use only the Java standard library.
- Read inputs from the method parameters and return the result; do not read from stdin.
- Do not print anything unless the Python code itself prints.

Think step by step about how the Python program behaves and how to implement it in Java, then write the final Java code inside a single ```java code block.

Python source code:
```python
{source_code}
```
"""


def adapt_target_interface(template: str, interface_mode: str = "function", target_interface: str = "") -> str:
    """Apply the same benchmark interface constraints to every inference method.

    Called on the template before inserting source code, so source literals are
    never rewritten while changing the Java entry-point requirements.
    """
    if interface_mode not in ("function", "stdio"):
        raise ValueError(f"unsupported interface mode: {interface_mode}")
    if interface_mode == "stdio":
        template = template.replace("- Do NOT add a main method.", "- Include public static void main(String[] args).")
        template = template.replace("- Do not add a main method.", "- Include public static void main(String[] args).")
        template = template.replace("class named `Solution`", "class named `Main`")
        template = template.replace("only the `Solution` class and no main method", "the complete `Main` class including its main method")
        template = template.replace("class Solution {", "class Main {")
        template = template.replace(
            "- Read inputs from the method parameters and return the result; do not read from stdin.",
            "- Read stdin and write stdout exactly as the Python program does.",
        )
    if target_interface:
        requirement = target_interface.strip()
        # Recency: repeat the hard constraint at the very end (existing).
        template += "\nRequired Java interface (apply exactly):\n" + requirement + "\n"
        # Primacy: also state it inside the constraint list, where the model
        # reads it before reasoning starts.  Long structured prompts otherwise
        # let the reasoning chain commit to a semantic method name first and
        # the trailing requirement is ignored (observed on TransCoder).
        # Function mode only: the stdio interface is a whole-program
        # description, which reads as noise inside a constraint bullet.
        if interface_mode == "function":
            for anchor in ("Constraints:\n", "Requirements:\n"):
                if anchor in template:
                    template = template.replace(
                        anchor,
                        anchor
                        + "- The Java entry point MUST implement exactly this interface: "
                        + requirement
                        + "\n",
                        1,
                    )
                    break
    return template


def build_cot_translation_prompt(
    source_code: str, interface_mode: str = "function", target_interface: str = ""
) -> str:
    """Return the zero-shot CoT translation prompt for a Python program."""
    return adapt_target_interface(COT_TRANSLATION_PROMPT, interface_mode, target_interface).replace(
        "{source_code}", source_code.strip()
    )


def build_translation_prompt(
    source_code: str, interface_mode: str = "function", target_interface: str = ""
) -> str:
    """
    Return the Stage II prompt for a Python source program.

    ``str.replace`` is used instead of ``str.format`` because the template
    contains literal Java braces.
    """
    return adapt_target_interface(TRANSLATION_PROMPT, interface_mode, target_interface).replace(
        "{source_code}", source_code.strip()
    )


def build_repair_prompt(source_code: str, java_code: str, feedback: str) -> str:
    """Return the Stage III repair prompt."""
    return (
        REPAIR_PROMPT.replace("{source_code}", source_code.strip())
        .replace("{java_code}", (java_code or "").strip())
        .replace("{feedback}", (feedback or "").strip())
    )


def build_reconstruction_prompt(source_code: str, java_code: str) -> str:
    """Return the Stage III rationale-reconstruction prompt."""
    return RATIONALE_RECONSTRUCTION_PROMPT.replace(
        "{source_code}", source_code.strip()
    ).replace("{java_code}", (java_code or "").strip())


def format_reasoning_target(r_exec: str, r_plan: str, java_code: str) -> str:
    """
    Render the canonical three-step completion string.

    This is exactly the format the Stage II parser consumes, so Stage III
    training targets and Stage II inference stay compatible.

    Args:
        r_exec: Execution-semantics analysis text.
        r_plan: Translation-plan text.
        java_code: The verified Java implementation.

    Returns:
        A string containing the three steps with a fenced ```java block.
    """
    return (
        f"{STEP1_HEADER}\n{(r_exec or '').strip()}\n\n"
        f"{STEP2_HEADER}\n{(r_plan or '').strip()}\n\n"
        f"{STEP3_HEADER}\n```java\n{(java_code or '').strip()}\n```\n"
    )


CPP_TEST_GENERATION_PROMPT = """Construct a C++17 test specification for the supplied Python reference function.

The reference payload contains real argument and expected values obtained by executing the Python program. Preserve every value and test exactly; do not invent, add, remove, or reorder tests.

Return only one JSON object with this schema:
{
  "function_name": "the original Python function name",
  "cpp_interface": "return_type function_name(parameter_type parameter_name, ...)",
  "return_type": "C++ return type",
  "parameters": [{"name": "argument name", "cpp_type": "C++ type"}],
  "tests": [
    {
      "arguments": ["C++ expression for each argument"],
      "expected": "C++ expression for the actual expected value",
      "comparison": "exact or tolerance"
    }
  ],
  "reference_cpp": "complete C++17 code containing class Solution and the correct function"
}

Use standard C++17 types and containers with equality operators, such as std::vector and std::map. Use tolerance only for floating-point results. The function must remain an instance-accessible member of Solution. The reference implementation is used only to validate the harness and must pass every test.

Reference payload:
```json
{reference_payload}
```
"""


CPP_TRANSLATION_PROMPT = """Please translate the following Python code into C++17.

Your goal is to produce C++ code that is semantically equivalent to the original Python program.

Constraints:
- Put the implementation inside a class named `Solution`.
- Implement exactly this required C++ interface: {cpp_interface}
- Preserve the original algorithm and semantics.
- Use only the C++17 standard library.
- Read inputs from the method parameters and return the result; do not read from stdin.
- Do not print anything unless the Python code itself prints.
- Do not add a main method.

Perform structured reasoning in exactly three steps before writing code:

Step 1 - Execution Semantics Understanding (R_exec)
Analyze how the Python program behaves during execution: overall purpose, control-flow structure, roles and type evolution of key variables, important intermediate states, and outputs.

Step 2 - Translation Planning (R_plan)
Explain how the Python program should be implemented in C++: type mapping, data structure mapping, API mapping, control-flow transformation, and language-specific pitfalls.

Step 3 - C++ Code
Generate the final C++17 implementation inside a ```cpp code block, containing only the `Solution` class and any necessary includes.

Python source code:
```python
{source_code}
```

Response format (follow it exactly):
Step 1 - Execution Semantics Understanding (R_exec)
<your analysis>

Step 2 - Translation Planning (R_plan)
<your plan>

Step 3 - C++ Code
```cpp
class Solution {
    // implementation
}
```
"""


def build_cpp_test_generation_prompt(reference_payload: str) -> str:
    """Return the GLM prompt for C++ test construction."""
    return CPP_TEST_GENERATION_PROMPT.replace("{reference_payload}", reference_payload)


CPP_REPAIR_PROMPT = """The following C++17 translation of a Python program failed verification. Fix it while preserving the required interface and the original algorithm.

Python source code:
```python
{source_code}
```

Current C++ code:
```cpp
{cpp_code}
```

Verification feedback:
{feedback}

Requirements:
- Put the implementation inside a class named `Solution`.
- Do not add a main method.
- Use only the C++17 standard library.
- Change only what is necessary to fix the failure.

Return only the corrected C++ code in a single ```cpp code block.
"""


def build_cpp_repair_prompt(
    source_code: str,
    cpp_code: str,
    feedback: str,
    interface_mode: str = "function",
    target_interface: str = "",
) -> str:
    """Build a one-round C++ repair prompt from real execution feedback."""
    template = adapt_cpp_target_interface(
        CPP_REPAIR_PROMPT, interface_mode, target_interface
    )
    return template.replace("{source_code}", source_code.strip()).replace(
        "{cpp_code}", (cpp_code or "").strip()
    ).replace("{feedback}", (feedback or "").strip())


CPP_DIRECT_PROMPT = """Translate the following Python code into C++17.

Requirements:
- Put the implementation inside a class named `Solution`.
- Do not add a main method.
- Use only the C++17 standard library.
- Preserve the algorithm and semantics exactly.

Return only the C++ code in a single ```cpp code block.

Python source code:
```python
{source_code}
```
"""

CPP_COT_TRANSLATION_PROMPT = """Please translate the following Python code into C++17.

Your goal is to produce C++ code that is semantically equivalent to the original Python program.

Constraints:
- Put the implementation inside a class named `Solution`.
- Do not add a main method.
- Use only the C++17 standard library.
- Preserve the original algorithm and semantics.
- Read inputs from the method parameters and return the result; do not read from stdin.

Think step by step about how the Python program behaves and how to implement it in C++, then write the final C++ code inside a single ```cpp code block.

Python source code:
```python
{source_code}
```
"""


def adapt_cpp_target_interface(
    template: str, interface_mode: str = "function", target_interface: str = ""
) -> str:
    """Adapt C++ prompts to a Solution method, free function, or stdio program."""
    if interface_mode not in ("function", "free_function", "stdio"):
        raise ValueError(f"unsupported interface mode: {interface_mode}")
    if interface_mode == "free_function":
        template = template.replace(
            "- Put the implementation inside a class named `Solution`.",
            "- Implement the required function at namespace scope; do not wrap it in a class.",
        )
        template = template.replace(
            "containing only the `Solution` class and any necessary includes",
            "containing the required free function and any necessary includes",
        )
        template = template.replace("class Solution {\n    // implementation\n}", "// required function definition")
    elif interface_mode == "stdio":
        template = template.replace(
            "- Put the implementation inside a class named `Solution`.",
            "- Produce a complete C++17 program with an `int main()` entry point.",
        )
        template = template.replace("- Do not add a main method.", "- Include `int main()`.")
        template = template.replace(
            "- Read inputs from the method parameters and return the result; do not read from stdin.",
            "- Read stdin and write stdout exactly as the Python program does.",
        )
        template = template.replace(
            "containing only the `Solution` class and any necessary includes",
            "containing the complete C++17 program, including main and necessary includes",
        )
        template = template.replace("class Solution {\n    // implementation\n}", "int main() {\n    // implementation\n}")
    if target_interface:
        template += "\nRequired C++ interface (apply exactly):\n" + target_interface.strip() + "\n"
    return template


def build_cpp_translation_prompt(
    source_code: str,
    cpp_interface: str = "",
    interface_mode: str = "function",
) -> str:
    """Return the structured Python-to-C++ translation prompt."""
    template = adapt_cpp_target_interface(
        CPP_TRANSLATION_PROMPT, interface_mode, cpp_interface
    )
    return template.replace("{cpp_interface}", cpp_interface.strip()).replace(
        "{source_code}", source_code.strip()
    )


def build_cpp_cot_translation_prompt(
    source_code: str, interface_mode: str = "function", target_interface: str = ""
) -> str:
    """Return the zero-shot CoT Python-to-C++ translation prompt."""
    return adapt_cpp_target_interface(
        CPP_COT_TRANSLATION_PROMPT, interface_mode, target_interface
    ).replace("{source_code}", source_code.strip())


def format_cpp_reasoning_target(r_exec: str, r_plan: str, cpp_code: str) -> str:
    """Render a C++ reasoning completion in the Stage II-compatible format."""
    return (
        f"{STEP1_HEADER}\n{(r_exec or '').strip()}\n\n"
        f"{STEP2_HEADER}\n{(r_plan or '').strip()}\n\n"
        "Step 3 - C++ Code\n"
        f"```cpp\n{(cpp_code or '').strip()}\n```\n"
    )


JAVA_PYTHON_DIRECT_PROMPT = """Translate the following Java code into Python 3.

Requirements:
- Implement the required Python interface exactly.
- Do not add test code or an `if __name__ == '__main__'` block.
- Use only the Python standard library.
- Preserve the algorithm and semantics exactly.

Return only the Python code in a single ```python code block.

Java source code:
```java
{source_code}
```
"""


def adapt_python_target_interface(
    template: str, interface_mode: str = "free_function", target_interface: str = ""
) -> str:
    """Adapt a Java-to-Python prompt to a function or complete stdio program."""
    if interface_mode not in ("function", "free_function", "stdio"):
        raise ValueError(f"unsupported interface mode: {interface_mode}")
    if interface_mode == "stdio":
        template = template.replace(
            "- Implement the required Python interface exactly.",
            "- Produce a complete Python 3 program that reads stdin and writes stdout.",
        ).replace(
            "- Do not add test code or an `if __name__ == '__main__'` block.",
            "- Include the program entry point, but do not add test code.",
        )
    if target_interface:
        template += "\nRequired Python interface (apply exactly):\n" + target_interface.strip() + "\n"
    return template


JAVA_PYTHON_TEST_GENERATION_PROMPT = """Construct a Python test specification for the supplied Java reference method.

The expected values are not supplied and you must not invent them. They will be measured by compiling and executing the Java reference with your test inputs. Your reference Python implementation will then be executed against those measured values.

Return only one JSON object with this schema:
{
  "java_function_name": "the SEMCODER_TARGET method name",
  "python_function_name": "the same method name",
  "python_interface": "Solution.method_name(parameter_name: python_type, ...) -> return_type",
  "parameters": [{"name": "Python-safe argument name", "python_type": "Python type"}],
  "tests": [
    {
      "java_arguments": ["valid Java expression for each argument"],
      "python_arguments": [JSON value corresponding to each Java argument]
    }
  ],
  "reference_python": "complete Python code defining class Solution and an instance method with the target name"
}

Provide three diverse tests covering typical and boundary inputs when possible. Use only positional arguments and JSON-compatible values. Java and Python arguments must describe the same inputs in the same order. Support non-void methods returning numbers, booleans, strings, null, arrays, Lists or Maps with simple values. Do not use custom objects, void results, non-finite floats or stdin. Preserve Java semantics including integer division, overflow behavior where relevant, null handling and mutation behavior. The reference Python method must be directly callable on Solution() and must not print.

Java target and source:
```json
{reference_payload}
```
"""


def build_java_python_test_generation_prompt(reference_payload: str) -> str:
    """Return the GLM prompt for Java-to-Python test construction."""
    return JAVA_PYTHON_TEST_GENERATION_PROMPT.replace("{reference_payload}", reference_payload)
