# SemTrans

Reference implementation of **SemTrans: Execution-Aware Code Translation with Structured Reasoning and Iterative Self-Training**.

The package supports Python→Java, Python→C++, and Java→Python translation. It includes the three-stage implementation, evaluation tools, tests, and datasets. Model checkpoints, experiment logs, and generated results are not included.

## Installation

```bash
cd SemTrans
pip install -r requirements.txt
export PYTHONPATH="$PWD"
```

Java verification requires `javac` and `java` (validated with JDK 21). C++ evaluation requires `g++` with C++17 support.

## Bundled data

| Dataset | Records | Path |
|---|---:|---|
| PyX | 93,456 | `data/PyX/pyx.jsonl` |
| D2 | 7,447 | `data/D2.jsonl` |
| D2 C++ tests | 7,270 | `data/D2_cpp_tests.jsonl` |
| JavaX | 30,000 | `data/JavaX/javax.jsonl` |
| JavaX Python tests | 9,758 | `data/JavaX/javax_fwd_python_tests.jsonl` |
| HumanEval-X | 164 per language split | `evaluation_dataset/ZhipuAI/humaneval-x/` |
| TransCoder cleaned | Java/C++/Python | `evaluation_dataset/TransCoder_cleaned/` |
| CodeNet | 200 programs per direction | `evaluation_dataset/codenet/` |

No dataset download is required. Paths can be changed in the YAML configs or with the `SEMTRANS_*_PATH` environment variables.

## Run

Smoke test with a small model:

```bash
python scripts/train.py --config configs/smoke_config.yaml --stage 1
python scripts/translate.py --model_path outputs/smoke/stage1 \
    --source_file examples/samples/sample_add.py --show_reasoning
python scripts/train.py --config configs/smoke_config.yaml --stage 3
```

Full Python-source training:

```bash
python scripts/train.py --config configs/default_config.yaml --stage 1
python scripts/train.py --config configs/default_config.yaml --stage 3
```

Evaluation (`--benchmark` accepts `humaneval_x`, `transcoder`, `codenet`, or `d2`):

```bash
# Python→Java
python scripts/evaluate.py --model_path <checkpoint> \
    --benchmark humaneval_x --output_dir outputs/humaneval_x

# Python→C++: add the target-language option
python scripts/evaluate.py --model_path <checkpoint> \
    --benchmark humaneval_x --target_language cpp --output_dir outputs/humaneval_x_cpp

# Java→Python direct translation
python scripts/evaluate.py --model_path <checkpoint> \
    --benchmark humaneval_x --target_language python --method direct \
    --output_dir outputs/humaneval_x_python
```

Run `python scripts/evaluate.py --help` for backends, quantization, baselines, and dataset overrides. API credentials are read at runtime and are not bundled.

Library use:

```python
from semtrans import StructuredReasoning

translator = StructuredReasoning(model_path="<checkpoint>")
result = translator.translate("def add(a, b):\n    return a + b\n")
print(result["target_code"])
```

## Checks

```bash
python scripts/check_environment.py
python -m pytest tests -q
```

## Layout

- `semtrans/`: three-stage implementation and utilities
- `scripts/`: training, translation, evaluation, and validation commands
- `configs/`: default, smoke, ablation, and multi-GPU configurations
- `data/`: PyX, D2, JavaX, and validated test harnesses
- `evaluation_dataset/`: HumanEval-X, TransCoder, and CodeNet
- `tests/`: pytest suite

Generated code is executed with timeouts but not sandboxed; use an isolated environment for untrusted code.

## License

MIT; see `LICENSE`. Bundled datasets retain their original licenses.
