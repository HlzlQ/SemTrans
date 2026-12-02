"""
Data loading, PyX adaptation, decontamination and tokenization utilities.

The PyX corpus is stored as JSONL records with exactly one non-empty task field
per record::

    {"id": "pyx_0", "nl": "...", "fwd_mnl": "", "bwd_mnl": "", "response": "..."}

``nl`` defines the intent-alignment task (NL -> code), ``fwd_mnl`` the forward
execution-simulation task and ``bwd_mnl`` the backward abstraction-reasoning
task; ``response`` is always the target completion.  Records are therefore
*mutually exclusive* per task, which is why :func:`build_stage1_samples` emits
one sample per record rather than three.

The decontamination pipeline follows the paper: a function-entry-name blacklist,
MinHash-LSH estimated Jaccard similarity (> 0.8) and CodeBERT cosine similarity
(> 0.85), applied in that order against the evaluation pool.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from semtrans.prompts import (
    TASK_BACKWARD,
    TASK_FORWARD,
    TASK_INTENT,
    TASK_TYPES,
    format_stage1_prompt,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

IGNORE_INDEX = -100

PYX_REQUIRED_FIELDS: Tuple[str, ...] = ("id", "nl", "fwd_mnl", "bwd_mnl", "response")
PYX_TASK_FIELDS: Tuple[str, ...] = ("nl", "fwd_mnl", "bwd_mnl")

#: Console error codes produced by the preamble-keyed tasks in PyX.
_MONOLOGUE_OPEN = "[MONOLOGUE]\n"
_MONOLOGUE_FULL = "[MONOLOGUE]"


# ---------------------------------------------------------------------------
# Raw loading
# ---------------------------------------------------------------------------

def load_jsonl(data_path: str) -> List[Dict]:
    """
    Load a JSONL file into a list of dictionaries.

    Args:
        data_path: Path to the ``.jsonl`` file.

    Returns:
        Parsed records; an empty list (with a warning) when the file is absent.
    """
    if not os.path.exists(data_path):
        logger.warning("Dataset file not found: %s", data_path)
        return []

    records: List[Dict] = []
    with open(data_path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logger.warning("Skipping malformed line %d: %s", line_number, exc)
    return records


def load_pyx_dataset(
    data_path: str,
    limit: Optional[int] = None,
    validate: bool = True,
) -> List[Dict]:
    """
    Load the PyX execution-semantics corpus.

    Args:
        data_path: Path to ``pyx.jsonl``.
        limit: Optional cap on the number of records read (useful for smoke runs).
        validate: When True, records that do not match the PyX schema are dropped
            and reported.

    Returns:
        List of PyX records with fields ``id``, ``nl``, ``fwd_mnl``,
        ``bwd_mnl``, ``response``.
    """
    logger.info("Loading PyX dataset from: %s", data_path)
    raw = load_jsonl(data_path)
    if limit is not None:
        raw = raw[:limit]

    if not validate:
        logger.info("Loaded %d PyX records", len(raw))
        return raw

    valid: List[Dict] = []
    dropped = 0
    for record in raw:
        problem = validate_pyx_record(record)
        if problem:
            dropped += 1
            if dropped <= 5:
                logger.warning("Dropping PyX record %s: %s", record.get("id"), problem)
        else:
            valid.append(record)

    logger.info("Loaded %d PyX records (%d dropped as invalid)", len(valid), dropped)
    return valid


def validate_pyx_record(record: Dict) -> Optional[str]:
    """
    Check that a record matches the PyX schema.

    Args:
        record: Candidate record.

    Returns:
        ``None`` when the record is valid, otherwise a human-readable reason.
    """
    missing = [key for key in PYX_REQUIRED_FIELDS if key not in record]
    if missing:
        return f"missing fields {missing}"
    if not str(record.get("response", "")).strip():
        return "empty response"
    counts = sum(bool(str(record.get(key, "")).strip()) for key in PYX_TASK_FIELDS)
    if counts != 1:
        return f"expected exactly one non-empty task field, found {counts}"
    return None


def load_translation_dataset(data_path: str, limit: Optional[int] = None) -> List[Dict]:
    """
    Load unlabeled/evaluation translation tasks.

    Each record must contain ``source_code`` and a list of test cases; the test
    cases are normalised to the schema consumed by
    :func:`semtrans.utils.java_runner.run_java_tests`.

    Args:
        data_path: Path to a JSONL file of translation tasks.
        limit: Optional cap on the number of records.

    Returns:
        List of normalised tasks.
    """
    logger.info("Loading translation dataset from: %s", data_path)
    raw = load_jsonl(data_path)
    if limit is not None:
        raw = raw[:limit]

    tasks: List[Dict] = []
    for record in raw:
        task = normalize_translation_task(record)
        if task is None:
            logger.warning(
                "Dropping translation task without source/test cases: %s",
                record.get("id") or record.get("task_id"),
            )
            continue
        tasks.append(task)

    logger.info("Loaded %d translation tasks", len(tasks))
    return tasks


def normalize_translation_task(record: Dict) -> Optional[Dict]:
    """
    Normalise a translation task record to the internal schema.

    Accepted source keys: ``source_code``, ``python``, ``src``.
    Accepted test keys: ``test_cases``, ``tests``, ``test_list``.

    Args:
        record: Raw task dictionary.

    Returns:
        ``{"id", "source_code", "test_cases"}`` or ``None`` if unusable.
    """
    source = record.get("source_code") or record.get("python") or record.get("src") or ""
    if not str(source).strip():
        return None

    tests = get_test_cases(record)
    if not tests:
        return None

    return {
        "id": str(record.get("id") or record.get("task_id") or ""),
        "source_code": str(source),
        "test_cases": tests,
    }


def get_test_cases(record: Dict) -> List[Dict]:
    """
    Return the normalised test-case list of a record.

    Args:
        record: Task dictionary using any of the supported key spellings.

    Returns:
        List of test-case dictionaries (empty when none are present).
    """
    for key in ("test_cases", "tests", "test_list"):
        value = record.get(key)
        if isinstance(value, list):
            return [case for case in value if isinstance(case, dict)]
    return []


def save_results(results: List[Dict], output_path: str) -> None:
    """
    Write results to a JSONL file, creating parent directories as needed.

    Args:
        results: Records to serialise.
        output_path: Destination path.
    """
    directory = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(directory, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    logger.info("Saved %d results to: %s", len(results), output_path)


# ---------------------------------------------------------------------------
# PyX -> Stage I task construction
# ---------------------------------------------------------------------------

def get_pyx_task_type(record: Dict) -> Optional[str]:
    """
    Infer the Stage I task type of a PyX record from its non-empty field.

    Args:
        record: PyX record.

    Returns:
        ``intent`` / ``forward`` / ``backward``, or ``None`` when ambiguous.
    """
    populated = [key for key in PYX_TASK_FIELDS if str(record.get(key, "")).strip()]
    if len(populated) != 1:
        return None
    return {"nl": TASK_INTENT, "fwd_mnl": TASK_FORWARD, "bwd_mnl": TASK_BACKWARD}[
        populated[0]
    ]


def _strip_opening_monologue(response: str) -> str:
    """
    Remove the ``[MONOLOGUE]`` header that the prompt already emitted.

    The PyX responses for the execution tasks begin with ``[MONOLOGUE]``; the
    prompt ends with the same opener, so completing the prompt would duplicate
    it.  Stripping keeps ``prompt + completion`` equal to the original text.

    Args:
        response: The ``response`` field of a forward/backward PyX record.

    Returns:
        The completion text starting at the first content line.
    """
    text = response.lstrip("\n")
    for opener in (_MONOLOGUE_OPEN, _MONOLOGUE_FULL + "\n"):
        if text.startswith(opener):
            text = text[len(opener):]
            break
    return text


def sample_pyx_records(
    records: Sequence[Dict],
    size: Optional[int] = None,
    seed: int = 42,
    balanced: bool = True,
) -> List[Dict]:
    """
    Sample PyX records, optionally balancing the three task types.

    The corpus file is grouped by task type (all ``nl`` records first, then all
    ``bwd_mnl``, then all ``fwd_mnl``), so a naive ``records[:size]`` slice
    yields intent samples only.  This helper draws roughly equal numbers of each
    task from the whole file, which is what the Stage I objective expects.

    Args:
        records: All loaded PyX records.
        size: Target number of records; ``None`` returns everything.
        seed: Shuffle seed (sampling is deterministic).
        balanced: Draw equally from the three task types when possible.

    Returns:
        The sampled records.
    """
    if size is None or size >= len(records):
        return list(records)

    if not balanced:
        shuffled = list(records)
        random.Random(seed).shuffle(shuffled)
        return shuffled[:size]

    by_task: Dict[str, List[Dict]] = {task: [] for task in TASK_TYPES}
    for record in records:
        task_type = get_pyx_task_type(record)
        if task_type is not None:
            by_task[task_type].append(record)

    rng = random.Random(seed)
    for pool in by_task.values():
        rng.shuffle(pool)

    quota = {task: size // len(TASK_TYPES) for task in TASK_TYPES}
    for task in TASK_TYPES[: size % len(TASK_TYPES)]:
        quota[task] += 1

    chosen: List[Dict] = []
    for task in TASK_TYPES:
        chosen.extend(by_task[task][: quota[task]])

    # Top up from whichever tasks still have records, so a corpus with an
    # uneven split still returns exactly ``size`` records when possible.
    if len(chosen) < size:
        taken = {id(record) for record in chosen}
        for task in TASK_TYPES:
            for record in by_task[task][quota[task]:]:
                if len(chosen) >= size:
                    break
                if id(record) not in taken:
                    chosen.append(record)
    rng.shuffle(chosen)
    return chosen[:size]


def build_stage1_samples(
    pyx_records: Sequence[Dict],
    lambda_weight: float = 1.0,
    task_types: Optional[Sequence[str]] = None,
) -> List[Dict]:
    """
    Convert PyX records into Stage I multi-task training samples.

    Every sample is a dict with keys ``id``, ``task_type``, ``prompt``,
    ``completion`` and ``weight``.  ``weight`` implements the task weighting of
    the joint loss ``L_intent + lambda * (L_fwd + L_bwd)``: intent samples get
    weight 1.0 and execution-reasoning samples get ``lambda_weight``.

    Args:
        pyx_records: Raw PyX records.
        lambda_weight: Weight of the forward/backward losses (lambda in paper).
        task_types: Optional subset of ``intent`` / ``forward`` / ``backward``.

    Returns:
        List of formatted training samples.
    """
    allowed = set(task_types) if task_types else set(TASK_TYPES)
    unknown = allowed - set(TASK_TYPES)
    if unknown:
        raise ValueError(f"unknown task types: {sorted(unknown)}")

    samples: List[Dict] = []
    for record in pyx_records:
        task_type = get_pyx_task_type(record)
        if task_type is None or task_type not in allowed:
            continue

        instruction = str(record[{"intent": "nl", "forward": "fwd_mnl", "backward": "bwd_mnl"}[task_type]])
        completion = str(record["response"])
        if task_type != TASK_INTENT:
            # The prompt already emitted the ``[MONOLOGUE]`` opener; strip the
            # duplicate from the completion so prompt+completion reproduces the
            # original PyX response text.
            completion = _strip_opening_monologue(completion)

        samples.append(
            {
                "id": str(record.get("id", f"pyx_{len(samples)}")),
                "task_type": task_type,
                "prompt": format_stage1_prompt(task_type, instruction),
                "completion": completion,
                "weight": 1.0 if task_type == TASK_INTENT else float(lambda_weight),
            }
        )

    return samples


def summarize_samples(samples: Sequence[Dict]) -> Dict[str, int]:
    """
    Count samples per task type.

    Args:
        samples: Stage I samples.

    Returns:
        Mapping ``task_type -> count`` (plus ``total``).
    """
    counts: Dict[str, int] = {task: 0 for task in TASK_TYPES}
    for sample in samples:
        counts[sample["task_type"]] = counts.get(sample["task_type"], 0) + 1
    counts["total"] = len(samples)
    return counts


def split_samples(
    samples: Sequence[Dict],
    train_ratio: float = 0.9,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Deterministically split a sample list into train/validation parts.

    Args:
        samples: Samples to split (not modified).
        train_ratio: Fraction assigned to the training split.
        seed: Shuffle seed.

    Returns:
        Tuple ``(train_samples, val_samples)``.
    """
    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    split_index = int(len(shuffled) * train_ratio)
    return shuffled[:split_index], shuffled[split_index:]


# ---------------------------------------------------------------------------
# Token accounting and token-matched controls (ablation support)
# ---------------------------------------------------------------------------

def whitespace_token_count(text: str) -> int:
    """
    Fallback token counter: whitespace-delimited words.

    Used when no tokenizer is available (unit tests, dry-run checks).  Training
    scripts should pass a tokenizer-backed counter for real accounting.
    """
    return len((text or "").split())


def sample_token_counts(
    samples: Sequence[Dict],
    count_fn=None,
) -> List[int]:
    """
    Token count (prompt + completion) of every sample.

    Args:
        samples: Samples with ``prompt``/``completion``.
        count_fn: ``str -> int`` token counter; defaults to
            :func:`whitespace_token_count`.  Pass a tokenizer-backed callable
            (e.g. ``lambda t: len(tokenizer(t).input_ids)``) for real budgets.

    Returns:
        One count per sample, in input order.
    """
    count_fn = count_fn or whitespace_token_count
    return [
        count_fn(str(sample.get("prompt", ""))) + count_fn(str(sample.get("completion", "")))
        for sample in samples
    ]


def training_sequence_counts(
    samples: Sequence[Dict],
    tokenizer,
    max_length: int = 4096,
    use_chat_template: bool = True,
) -> List[Dict[str, int]]:
    """Count tokens after the same prompt formatting and truncation as training."""
    counts = []
    for sample in samples:
        encoded = tokenize_prompt_completion(
            tokenizer,
            str(sample.get("prompt", "")),
            str(sample.get("completion", "")),
            max_length=max_length,
            use_chat_template=use_chat_template,
        )
        labels = encoded["labels"]
        counts.append(
            {
                "input_tokens": len(encoded["input_ids"]),
                "supervised_tokens": sum(label != IGNORE_INDEX for label in labels),
            }
        )
    return counts


def tokenizer_count_fn(tokenizer, batch_size: int = 256):
    """
    Build a fast tokenizer-backed token counter.

    Args:
        tokenizer: Hugging Face tokenizer.
        batch_size: Hint for callers that batch; the returned callable encodes
            one text at a time using the fast tokenizer.

    Returns:
        Callable ``str -> int`` that counts tokens without special tokens.
    """
    def _count(text: str) -> int:
        if not text:
            return 0
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    return _count


def match_token_budget(
    samples: Sequence[Dict],
    token_budget: int,
    seed: int = 42,
    count_fn=None,
    sample_counts: Optional[Sequence[int]] = None,
) -> Tuple[List[Dict], int]:
    """
    Select samples whose total token count matches ``token_budget``.

    The pool is shuffled deterministically and consumed in order; when the
    pool is smaller than the budget it is cycled (re-shuffled per pass), so a
    control arm can be upsampled to the exact budget of the treatment arm.
    The final sample is included whole, so the realised total is the smallest
    total ``>= token_budget`` (empty pool or non-positive budget return an
    empty selection).

    Args:
        samples: Candidate samples with ``prompt``/``completion``.
        token_budget: Target total tokens (prompt + completion).
        seed: Shuffle seed; different seeds give different matched subsets.
        count_fn: Token counter; defaults to :func:`whitespace_token_count`.

    Returns:
        Tuple ``(selected, realised_tokens)``.
    """
    pool = list(samples)
    if not pool:
        return [], 0
    count_fn = count_fn or whitespace_token_count
    counts = (
        [int(count) for count in sample_counts]
        if sample_counts is not None
        else sample_token_counts(pool, count_fn)
    )
    if len(counts) != len(pool) or any(count < 0 for count in counts):
        raise ValueError("sample_counts must contain one non-negative count per sample")
    if token_budget > 0 and not any(counts):
        raise ValueError("cannot meet a positive token budget with zero-length samples")

    order = list(range(len(pool)))
    rng = random.Random(seed)
    rng.shuffle(order)

    selected: List[Dict] = []
    realised = 0
    while realised < token_budget:
        progressed = False
        for index in order:
            if realised >= token_budget:
                break
            selected.append(pool[index])
            realised += counts[index]
            progressed = True
        if not progressed:  # budget <= 0
            break
        rng.shuffle(order)
    return selected, realised


# ---------------------------------------------------------------------------
# Filtering / decontamination
# ---------------------------------------------------------------------------

def filter_by_test_coverage(
    samples: Sequence[Dict],
    min_tests: int = 3,
) -> List[Dict]:
    """
    Keep only samples whose unit-test count exceeds ``min_tests``.

    The paper's criterion is "more than three unit test cases", implemented as
    ``len(tests) > min_tests`` with ``min_tests=3``.

    Args:
        samples: Candidate tasks.
        min_tests: Exclusive lower bound on the number of test cases.

    Returns:
        Filtered samples.
    """
    filtered = [s for s in samples if len(get_test_cases(s)) > min_tests]
    logger.info(
        "Test-coverage filter (> %d tests): %d -> %d samples",
        min_tests,
        len(samples),
        len(filtered),
    )
    return filtered


def extract_function_names(code: str) -> Set[str]:
    """
    Extract top-level function/method entry names from Python source.

    Uses :mod:`ast` when the source parses, and falls back to a regular
    expression for fragments that do not (e.g. truncated solutions).

    Args:
        code: Python source text.

    Returns:
        Set of function names.
    """
    if not code:
        return set()
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return set(re.findall(r"\bdef\s+([A-Za-z_]\w*)\s*\(", code))
    names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    return names


def build_function_name_blacklist(test_samples: Sequence[Dict]) -> Set[str]:
    """
    Collect the entry names of the evaluation samples.

    Args:
        test_samples: Evaluation tasks.

    Returns:
        Set of function names that must not appear in the training pool.
    """
    blacklist: Set[str] = set()
    for sample in test_samples:
        blacklist |= extract_function_names(str(sample.get("source_code", "")))
    return blacklist


def filter_by_function_name(
    train_samples: Sequence[Dict],
    blacklist: Set[str],
    keep_if_any_match: bool = False,
) -> List[Dict]:
    """
    Remove training samples that share a function entry name with the test pool.

    Args:
        train_samples: Training candidates.
        blacklist: Names collected from the evaluation set.
        keep_if_any_match: When True the filter keeps matching samples and drops
            the rest (should therefore be left False; kept for explicit
            assertions in tests).

    Returns:
        Remaining samples.
    """
    kept: List[Dict] = []
    for sample in train_samples:
        overlap = extract_function_names(str(sample.get("source_code", ""))) & blacklist
        matches = bool(overlap)
        if matches == keep_if_any_match:
            kept.append(sample)
    logger.info(
        "Function-name blacklist filter: %d -> %d samples (blacklist size %d)",
        len(train_samples),
        len(kept),
        len(blacklist),
    )
    return kept


_TOKEN_RE = re.compile(r"[A-Za-z_]\w*|\d+|[^\s\w]")


def code_shingles(code: str, size: int = 5) -> Set[str]:
    """
    Convert source code into a set of token n-grams (shingles).

    Args:
        code: Source text.
        size: Shingle width in tokens.

    Returns:
        Set of shingle strings.
    """
    tokens = _TOKEN_RE.findall(code or "")
    if len(tokens) < size:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i:i + size]) for i in range(len(tokens) - size + 1)}


def build_minhash_lsh(
    reference_codes: Sequence[str],
    threshold: float = 0.8,
    num_perm: int = 128,
    shingle_size: int = 5,
):
    """
    Fit a MinHash-LSH index over the reference (evaluation) code fragments.

    Args:
        reference_codes: Code fragments to index.
        threshold: Jaccard threshold used to configure the LSH bands.
        num_perm: Number of MinHash permutations.
        shingle_size: Token shingle width.

    Returns:
        A tuple ``(lsh, minhashes)`` where ``minhashes`` is aligned with
        ``reference_codes``.
    """
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "datasketch is required for MinHash decontamination: "
            "pip install datasketch"
        ) from exc

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    minhashes: List["MinHash"] = []
    for index, code in enumerate(reference_codes):
        minhash = MinHash(num_perm=num_perm)
        for shingle in code_shingles(code, shingle_size):
            minhash.update(shingle.encode("utf-8"))
        lsh.insert(f"ref{index}", minhash)
        minhashes.append(minhash)
    return lsh, minhashes


def minhash_jaccard(
    code: str,
    minhashes: Sequence["MinHash"],
    num_perm: int = 128,
    shingle_size: int = 5,
) -> float:
    """
    Maximum estimated Jaccard similarity of ``code`` against reference hashes.

    Args:
        code: Candidate code fragment.
        minhashes: Reference MinHash objects.
        num_perm: Number of permutations (must match the references).
        shingle_size: Token shingle width.

    Returns:
        Highest estimated Jaccard similarity, or 0.0 for an empty reference set.
    """
    from datasketch import MinHash

    if not minhashes:
        return 0.0
    candidate = MinHash(num_perm=num_perm)
    for shingle in code_shingles(code, shingle_size):
        candidate.update(shingle.encode("utf-8"))
    return max(candidate.jaccard(reference) for reference in minhashes)


def filter_by_minhash(
    train_samples: Sequence[Dict],
    test_samples: Sequence[Dict],
    threshold: float = 0.8,
    num_perm: int = 128,
    shingle_size: int = 5,
    use_lsh: bool = True,
    lsh_reference_limit: int = 2000,
) -> List[Dict]:
    """
    Drop training samples whose estimated Jaccard similarity exceeds ``threshold``.

    The estimate itself is computed against *every* reference MinHash, so a
    sample is dropped whenever its estimated Jaccard exceeds the cut-off.  LSH is
    only used as a shortlist accelerator when the reference set is large: its
    banding gives false negatives near the threshold, which would silently let
    near-duplicates through if the decision were based on the query result alone.

    Args:
        train_samples: Training candidates.
        test_samples: Evaluation tasks used as references.
        threshold: Jaccard cut-off (paper: 0.8).
        num_perm: Number of MinHash permutations.
        shingle_size: Token shingle width.
        use_lsh: Use an LSH shortlist when the reference set is large.
        lsh_reference_limit: Reference size above which the shortlist is used.

    Returns:
        Remaining training samples.
    """
    reference_codes = [str(s.get("source_code", "")) for s in test_samples]
    if not reference_codes:
        logger.warning("MinHash filter skipped: empty reference set")
        return list(train_samples)

    lsh, minhashes = build_minhash_lsh(
        reference_codes, threshold=threshold, num_perm=num_perm, shingle_size=shingle_size
    )
    from datasketch import MinHash

    shortlist = use_lsh and len(reference_codes) > lsh_reference_limit

    kept: List[Dict] = []
    for sample in train_samples:
        code = str(sample.get("source_code", ""))
        candidate = MinHash(num_perm=num_perm)
        for shingle in code_shingles(code, shingle_size):
            candidate.update(shingle.encode("utf-8"))

        if shortlist:
            neighbours = lsh.query(candidate)
            if not neighbours:
                kept.append(sample)
                continue
            indices = [int(name[len("ref"):]) for name in neighbours]
            similarity = max(candidate.jaccard(minhashes[i]) for i in indices)
        else:
            similarity = max(candidate.jaccard(reference) for reference in minhashes)

        if similarity <= threshold:
            kept.append(sample)

    logger.info(
        "MinHash filter (Jaccard > %.2f): %d -> %d samples",
        threshold,
        len(train_samples),
        len(kept),
    )
    return kept


class CodeEmbedder:
    """
    Thin wrapper around a CodeBERT encoder producing L2-normalised embeddings.

    Embeddings are the ``[CLS]`` states of CodeBERT -- the representation the
    model was pre-trained to use for sequence-level similarity -- followed by L2
    normalisation, so a dot product equals the cosine similarity.  The model is
    loaded lazily and cached on the instance.

    Note:
        Raw CodeBERT cosines between *any* two Python programs are strongly
        anisotropic.  Measured on 200 distinct D2 programs, the full pairwise
        cosine distribution is min 0.913 / median 0.989 / max 1.000: **every**
        pair exceeds the paper's 0.85 cut-off.  Applying that threshold to raw
        cosines therefore removes the entire training pool, which cannot be what
        the original pipeline did.

        :func:`filter_by_embedding` keeps the paper's rule as the default and
        reports the true removal count; ``center=True`` subtracts the mean
        embedding direction first (a standard anisotropy correction that makes
        cosine a usable similarity), which restores a discriminative filter.
        Neither setting is tuned to reproduce a published number.

    Args:
        model_name: HuggingFace model id or a local directory.
        device: Torch device string; defaults to CUDA when available.
        max_length: Token truncation length.
        batch_size: Encoding batch size.
        center: Subtract the mean embedding direction before normalising.
    """

    def __init__(
        self,
        model_name: str = "microsoft/codebert-base",
        device: Optional[str] = None,
        max_length: int = 512,
        batch_size: int = 32,
        center: bool = False,
    ):
        """
        Initialise the embedder.

        Args:
            model_name: HuggingFace model id or a local directory.
            device: Torch device string; defaults to CUDA when available.
            max_length: Token truncation length.
            batch_size: Encoding batch size.
            center: Subtract the mean direction when encoding (see class note).
        """
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.center = center
        self._device_override = device
        self._tokenizer = None
        self._model = None
        self._device = None
        self._mean_direction = None

    def _ensure_loaded(self) -> None:
        """Load tokenizer and model on first use."""
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._device = self._device_override or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name)
        self._model.to(self._device)
        self._model.eval()

    def fit_reference(self, texts: Sequence[str]) -> None:
        """
        Estimate the mean embedding direction used to de-anisotropise cosines.

        Required before :meth:`encode` when ``center=True``.  The mean must be
        estimated on a broad sample of code (a handful of programs is not
        enough -- with one reference the mean *is* that program and every
        centred vector collapses towards it), and the same mean must then be
        used for the training pool and the evaluation set.

        Args:
            texts: Reference code fragments (tens to thousands).
        """
        import torch

        if len(texts) < 2:
            raise ValueError(
                "fit_reference needs at least two programs to estimate a mean direction"
            )
        self._ensure_loaded()
        raw = self._encode_raw(list(texts))
        self._mean_direction = raw.mean(dim=0, keepdim=True)
        self._mean_direction = torch.nn.functional.normalize(
            self._mean_direction, p=2, dim=1
        )

    def _encode_raw(self, texts: Sequence[str]) -> "object":
        """
        Compute uncentred, L2-normalised CLS embeddings.

        Args:
            texts: Source code fragments.

        Returns:
            A ``(len(texts), hidden)`` float32 tensor on CPU.
        """
        import torch

        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None

        outputs: List["torch.Tensor"] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start:start + self.batch_size])
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self._device)
                hidden = self._model(**encoded).last_hidden_state
                pooled = torch.nn.functional.normalize(hidden[:, 0], p=2, dim=1)
                outputs.append(pooled.float().cpu())
        return torch.cat(outputs, dim=0) if outputs else torch.zeros((0, 1))

    def encode(self, texts: Sequence[str]) -> "object":
        """
        Encode texts into normalised embeddings.

        Args:
            texts: Source code fragments.

        Returns:
            A ``(len(texts), hidden)`` float32 tensor on CPU.
        """
        import torch

        raw = self._encode_raw(list(texts))
        if not self.center:
            return raw
        if self._mean_direction is None:
            raise RuntimeError(
                "center=True requires fit_reference() to be called first"
            )
        centred = raw - self._mean_direction
        return torch.nn.functional.normalize(centred, p=2, dim=1)


def filter_by_embedding(
    train_samples: Sequence[Dict],
    test_samples: Sequence[Dict],
    threshold: float = 0.85,
    embedder: Optional[CodeEmbedder] = None,
    max_reference: Optional[int] = None,
) -> List[Dict]:
    """
    Drop training samples whose CodeBERT cosine similarity exceeds ``threshold``.

    Args:
        train_samples: Training candidates.
        test_samples: Evaluation tasks used as references.
        threshold: Cosine cut-off (paper: 0.85).
        embedder: Optional pre-configured :class:`CodeEmbedder`.
        max_reference: Optional cap on the number of reference samples embedded.

    Returns:
        Remaining training samples.
    """
    import torch

    reference_codes = [str(s.get("source_code", "")) for s in test_samples]
    if not reference_codes:
        logger.warning("CodeBERT filter skipped: empty reference set")
        return list(train_samples)
    if max_reference is not None:
        reference_codes = reference_codes[:max_reference]

    embedder = embedder or CodeEmbedder()
    if getattr(embedder, "center", False) and getattr(embedder, "_mean_direction", None) is None:
        embedder.fit_reference(reference_codes)
    reference_embeddings = embedder.encode(reference_codes)

    kept: List[Dict] = []
    dropped = 0
    for sample in train_samples:
        code = str(sample.get("source_code", ""))
        embedding = embedder.encode([code])
        similarity = float(torch.mm(embedding, reference_embeddings.T).max())
        if similarity > threshold:
            dropped += 1
            continue
        kept.append(sample)

    logger.info(
        "CodeBERT cosine filter (> %.2f): %d -> %d samples",
        threshold,
        len(train_samples),
        len(kept),
    )
    return kept


@dataclass
class DecontaminationReport:
    """Per-stage sample counts of the decontamination pipeline."""

    initial: int = 0
    after_name_blacklist: int = 0
    after_minhash: int = 0
    after_embedding: int = 0
    settings: Dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        """Return a JSON-serialisable summary."""
        return {
            "initial": self.initial,
            "after_function_name_blacklist": self.after_name_blacklist,
            "after_minhash_lsh": self.after_minhash,
            "after_codebert_embedding": self.after_embedding,
            "removed_by_name_blacklist": self.initial - self.after_name_blacklist,
            "removed_by_minhash": self.after_name_blacklist - self.after_minhash,
            "removed_by_codebert": self.after_minhash - self.after_embedding,
            "settings": self.settings,
        }


def run_decontamination(
    train_samples: Sequence[Dict],
    test_samples: Sequence[Dict],
    similarity_threshold: float = 0.8,
    embedding_threshold: float = 0.85,
    use_embedding: bool = True,
    embedder: Optional[CodeEmbedder] = None,
    num_perm: int = 128,
    shingle_size: int = 5,
    max_reference: Optional[int] = None,
) -> Tuple[List[Dict], DecontaminationReport]:
    """
    Run the three-stage decontamination pipeline.

    Stages, in paper order: function-entry-name blacklist, MinHash-LSH Jaccard
    filter, CodeBERT cosine filter.

    Args:
        train_samples: Training candidates.
        test_samples: Evaluation tasks used as references.
        similarity_threshold: MinHash Jaccard cut-off.
        embedding_threshold: CodeBERT cosine cut-off.
        use_embedding: Set to False to skip the (expensive) embedding stage.
        embedder: Optional pre-configured embedder.
        num_perm: MinHash permutations.
        shingle_size: Token shingle width.
        max_reference: Optional cap on reference samples for the embedding stage.

    Returns:
        Tuple of (decontaminated samples, report).
    """
    report = DecontaminationReport(
        initial=len(train_samples),
        settings={
            "jaccard_threshold": similarity_threshold,
            "cosine_threshold": embedding_threshold,
            "minhash_num_perm": num_perm,
            "shingle_size": shingle_size,
            "use_embedding": use_embedding,
            "test_reference_size": len(test_samples),
        },
    )

    blacklist = build_function_name_blacklist(test_samples)
    remaining = filter_by_function_name(train_samples, blacklist)
    report.after_name_blacklist = len(remaining)

    remaining = filter_by_minhash(
        remaining,
        test_samples,
        threshold=similarity_threshold,
        num_perm=num_perm,
        shingle_size=shingle_size,
    )
    report.after_minhash = len(remaining)

    if use_embedding:
        remaining = filter_by_embedding(
            remaining,
            test_samples,
            threshold=embedding_threshold,
            embedder=embedder,
            max_reference=max_reference,
        )
    report.after_embedding = len(remaining)

    logger.info("Decontamination summary: %s", json.dumps(report.as_dict()))
    return remaining, report


def decontaminate_dataset(
    train_samples: Sequence[Dict],
    test_samples: Sequence[Dict],
    similarity_threshold: float = 0.8,
    embedding_threshold: float = 0.85,
    use_embedding: bool = True,
) -> List[Dict]:
    """
    Backwards-compatible wrapper returning only the decontaminated samples.

    Args:
        train_samples: Training candidates.
        test_samples: Evaluation tasks.
        similarity_threshold: MinHash Jaccard cut-off.
        embedding_threshold: CodeBERT cosine cut-off.
        use_embedding: Set to False to skip the embedding stage.

    Returns:
        Decontaminated training samples.
    """
    samples, _ = run_decontamination(
        train_samples,
        test_samples,
        similarity_threshold=similarity_threshold,
        embedding_threshold=embedding_threshold,
        use_embedding=use_embedding,
    )
    return samples


def split_dataset(samples: Sequence[Dict], train_ratio: float = 0.9, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    """
    Split samples into train/validation parts without mutating the input.

    Args:
        samples: Samples to split.
        train_ratio: Fraction assigned to the training split.
        seed: Shuffle seed.

    Returns:
        Tuple ``(train_samples, val_samples)``.
    """
    train, val = split_samples(samples, train_ratio=train_ratio, seed=seed)
    logger.info("Split dataset: %d train, %d val", len(train), len(val))
    return train, val


# ---------------------------------------------------------------------------
# Tokenization helpers shared by Stage I and Stage III
# ---------------------------------------------------------------------------

def render_prompt(
    tokenizer,
    prompt: str,
    use_chat_template: bool = True,
) -> str:
    """
    Render a raw prompt through the model's chat template when available.

    Instruct-tuned base models (e.g. Qwen2.5-Coder-Instruct) are trained with a
    chat template, so both training and inference must apply it consistently.

    Args:
        tokenizer: HuggingFace tokenizer.
        prompt: Raw instruction text.
        use_chat_template: Whether to apply the chat template when present.

    Returns:
        Text ready to be tokenized as the model input.
    """
    template = getattr(tokenizer, "chat_template", None)
    if use_chat_template and template:
        messages = [{"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return prompt


def tokenize_prompt_completion(
    tokenizer,
    prompt: str,
    completion: str,
    max_length: int = 4096,
    use_chat_template: bool = True,
    add_eos: bool = True,
) -> Dict[str, List[int]]:
    """
    Tokenize a prompt/completion pair with loss masked on the prompt.

    The completion is truncated first (so the instruction is never cut) and the
    final sequence is then truncated from the right to ``max_length``.

    Args:
        tokenizer: HuggingFace tokenizer.
        prompt: Instruction text.
        completion: Target text.
        max_length: Maximum total sequence length.
        use_chat_template: Apply the tokenizer's chat template to the prompt.
        add_eos: Append the EOS token to the completion.

    Returns:
        Dictionary with ``input_ids``, ``labels`` (``-100`` over the prompt) and
        ``task_type``-free metadata ``prompt_length``.
    """
    rendered = render_prompt(tokenizer, prompt, use_chat_template=use_chat_template)
    prompt_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    if add_eos:
        eos_id = tokenizer.eos_token_id
        if eos_id is not None and (not completion_ids or completion_ids[-1] != eos_id):
            completion_ids = completion_ids + [eos_id]

    # Reserve at least half of the budget for the completion so the target is
    # never entirely truncated away.
    completion_budget = max(max_length // 2, max_length - len(prompt_ids))
    completion_ids = completion_ids[:completion_budget]

    # If the prompt alone exceeds the remaining budget, drop its head rather
    # than its tail: the tail holds the source program and the response-format
    # instructions, which is what the model must condition on.
    overflow = len(prompt_ids) + len(completion_ids) - max_length
    truncated_prompt = False
    if overflow > 0:
        prompt_ids = prompt_ids[overflow:]
        truncated_prompt = True

    input_ids = prompt_ids + completion_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + completion_ids
    return {
        "input_ids": input_ids,
        "labels": labels,
        "prompt_length": len(prompt_ids),
        "prompt_truncated": truncated_prompt,
    }


def make_lm_dataset(samples: Sequence[Dict], tokenizer, max_length: int = 4096,
                    use_chat_template: bool = True, weight_key: Optional[str] = None):
    """
    Build a lazily-tokenizing ``torch.utils.data.Dataset`` of LM samples.

    Args:
        samples: Dicts containing ``prompt`` and ``completion``.
        tokenizer: HuggingFace tokenizer.
        max_length: Maximum sequence length.
        use_chat_template: Apply the tokenizer's chat template.
        weight_key: Optional key holding a per-sample loss weight.

    Returns:
        A ``torch.utils.data.Dataset`` yielding ``input_ids``/``labels``.
    """
    from torch.utils.data import Dataset

    class TokenizedLMDataset(Dataset):
        """Prompt/completion dataset tokenized on demand."""

        def __init__(self):
            self.samples = list(samples)
            self.tokenizer = tokenizer
            self.max_length = max_length
            self.use_chat_template = use_chat_template
            self.weight_key = weight_key

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, index: int) -> Dict:
            sample = self.samples[index]
            encoded = tokenize_prompt_completion(
                self.tokenizer,
                sample["prompt"],
                sample["completion"],
                max_length=self.max_length,
                use_chat_template=self.use_chat_template,
            )
            item = {
                "input_ids": encoded["input_ids"],
                "labels": encoded["labels"],
            }
            if self.weight_key is not None:
                item["loss_weight"] = float(sample.get(self.weight_key, 1.0))
            return item

    return TokenizedLMDataset()


class DataCollatorForCausalLM:
    """
    Dynamic right-padding collator for causal-LM prompt/completion training.

    Replaces the previous ``padding="max_length"`` strategy, which wasted compute
    on short samples.  Padding positions are ignored by the loss (``-100``).
    """

    def __init__(self, tokenizer, pad_to_multiple_of: Optional[int] = 8):
        """
        Args:
            tokenizer: Tokenizer supplying the pad token id.
            pad_to_multiple_of: Optional alignment for tensor-core friendliness.
        """
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: Sequence[Dict]) -> Dict:
        """
        Pad a batch of tokenized samples.

        Args:
            features: Items produced by :func:`make_lm_dataset`.

        Returns:
            Dictionary of batched tensors.
        """
        import torch

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id

        max_len = max(len(feature["input_ids"]) for feature in features)
        if self.pad_to_multiple_of:
            remainder = max_len % self.pad_to_multiple_of
            if remainder:
                max_len += self.pad_to_multiple_of - remainder

        batch_input_ids, batch_labels, batch_mask = [], [], []
        for feature in features:
            ids = list(feature["input_ids"])
            labels = list(feature["labels"])
            padding = max_len - len(ids)
            batch_input_ids.append(ids + [pad_id] * padding)
            batch_labels.append(labels + [IGNORE_INDEX] * padding)
            batch_mask.append([1] * len(ids) + [0] * padding)

        batch = {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }
        if "loss_weight" in features[0]:
            batch["loss_weight"] = torch.tensor(
                [float(feature.get("loss_weight", 1.0)) for feature in features],
                dtype=torch.float,
            )
        return batch
