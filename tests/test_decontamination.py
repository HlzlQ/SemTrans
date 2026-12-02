"""
Tests for the three-stage decontamination pipeline.

The pipeline is checked against *synthetic but realistic* code pairs whose
similarity is known by construction, so each filter stage can be verified in
isolation, plus one end-to-end run that asserts the reported counts are
monotonically decreasing and internally consistent.
"""

from __future__ import annotations

import pytest

from semtrans.utils.data_utils import (
    build_function_name_blacklist,
    code_shingles,
    extract_function_names,
    filter_by_function_name,
    filter_by_minhash,
    filter_by_test_coverage,
    run_decontamination,
)


def _task(code: str, task_id: str = "t") -> dict:
    return {"id": task_id, "source_code": code, "test_cases": [{"call": "s.f()", "expected": "1"}]}


UNIQUE_CODE = '''def filter_strings_by_prefix(list_of_strings, prefix):
    filtered = []
    for string in list_of_strings:
        if string.startswith(prefix):
            filtered.append(string)
    return filtered
'''

#: The same program with a trailing comment: token 5-gram Jaccard ~0.86 against
#: UNIQUE_CODE, i.e. above the paper's 0.8 cut-off.  This is precisely the
#: structural overlap MinHash decontamination is meant to catch.
NEAR_DUPLICATE = UNIQUE_CODE + '''    # computed above
'''

#: Same entry name as UNIQUE_CODE but implemented differently: caught by the
#: blacklist stage, not by structural similarity.
SAME_NAME_DIFFERENT_BODY = '''def filter_strings_by_prefix(list_of_strings, prefix):
    out = []
    index = 0
    while index < len(list_of_strings):
        if list_of_strings[index][:len(prefix)] == prefix:
            out.append(list_of_strings[index])
        index += 1
    return out
'''

#: A small but varied code sample used to estimate the CodeBERT mean direction in
#: the centring tests.  A single reference program is not enough: the mean would
#: then be that program itself.
BACKGROUND_CORPUS = [
    "def mean(xs):\n    return sum(xs) / len(xs)\n",
    "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    "class Node:\n    def __init__(self, value):\n        self.value = value\n        self.next = None\n",
    "import json\n\ndef load(path):\n    with open(path) as handle:\n"
    "        return json.load(handle)\n",
    "def is_even(x):\n    return x % 2 == 0\n",
    "def count_words(text):\n    counts = {}\n    for word in text.split():\n"
    "        counts[word] = counts.get(word, 0) + 1\n    return counts\n",
    "def merge(a, b):\n    return sorted(a + b)\n",
    "def unique(items):\n    return list(dict.fromkeys(items))\n",
]


UNRELATED = '''def reverse_linked_list(head):
    previous = None
    current = head
    while current:
        following = current.next
        current.next = previous
        previous = current
        current = following
    return previous
'''


def test_extract_function_names_handles_fragments():
    assert extract_function_names("def alpha(x):\n    return x") == {"alpha"}
    # Truncated source that does not parse must still yield the name.
    assert extract_function_names("def beta(x:\n    return x") == {"beta"}
    assert extract_function_names("") == set()


def test_code_shingles_are_token_ngrams():
    shingles = code_shingles("for i in range(10): print(i)", size=3)
    assert shingles
    assert all(len(shingle.split()) == 3 for shingle in shingles)
    # Short inputs produce a single shingle rather than an index error.
    assert code_shingles("x", size=5)


def test_function_name_blacklist_filter():
    blacklist = build_function_name_blacklist([_task(UNIQUE_CODE)])
    assert "filter_strings_by_prefix" in blacklist

    train = [_task(UNIQUE_CODE, "a"), _task(UNRELATED, "b")]
    kept = filter_by_function_name(train, blacklist)
    assert [item["id"] for item in kept] == ["b"]


def test_minhash_filter_removes_near_duplicates_and_keeps_unrelated():
    pytest.importorskip("datasketch")
    test_samples = [_task(UNIQUE_CODE)]
    train = [
        _task(NEAR_DUPLICATE, "dup"),
        _task(UNRELATED, "unrelated"),
    ]
    kept = filter_by_minhash(train, test_samples, threshold=0.8)
    ids = [item["id"] for item in kept]
    assert "dup" not in ids, "near-duplicate must be filtered by MinHash"
    assert "unrelated" in ids


def test_minhash_is_threshold_sensitive():
    pytest.importorskip("datasketch")
    from semtrans.utils.data_utils import build_minhash_lsh, minhash_jaccard

    _, hashes = build_minhash_lsh([UNIQUE_CODE])
    duplicate_similarity = minhash_jaccard(NEAR_DUPLICATE, hashes)
    unrelated_similarity = minhash_jaccard(UNRELATED, hashes)
    assert duplicate_similarity > 0.8
    assert unrelated_similarity < 0.8
    assert duplicate_similarity > unrelated_similarity


def test_test_coverage_filter_uses_strict_greater_than():
    tasks = [
        {"source_code": "x", "test_cases": [{"call": "a", "expected": "1"}] * 3},
        {"source_code": "y", "test_cases": [{"call": "a", "expected": "1"}] * 4},
    ]
    kept = filter_by_test_coverage(tasks, min_tests=3)
    assert len(kept) == 1
    assert kept[0]["source_code"] == "y"


def test_full_pipeline_counts_are_consistent():
    pytest.importorskip("datasketch")
    test_samples = [_task(UNIQUE_CODE)]
    train = [
        _task(UNIQUE_CODE, "same_name"),
        _task(NEAR_DUPLICATE, "near_dup"),
        _task(SAME_NAME_DIFFERENT_BODY, "same_name_other_body"),
        _task(UNRELATED, "unrelated"),
    ]

    kept, report = run_decontamination(
        train, test_samples, similarity_threshold=0.8, use_embedding=False
    )
    summary = report.as_dict()

    assert summary["initial"] == 4
    assert summary["after_function_name_blacklist"] == 1
    assert summary["after_minhash_lsh"] == 1
    assert summary["removed_by_name_blacklist"] == 3
    assert len(kept) == 1
    assert kept[0]["id"] == "unrelated"
    # Counts must be monotonically non-increasing across stages.
    counts = [
        summary["initial"],
        summary["after_function_name_blacklist"],
        summary["after_minhash_lsh"],
        summary["after_codebert_embedding"],
    ]
    assert counts == sorted(counts, reverse=True)


def test_embedding_stage_with_codebert():
    """
    The CodeBERT stage requires the model; skip cleanly when unavailable.

    Two things are asserted: the stage runs and returns a subset, and it ranks a
    near-duplicate above an unrelated program (i.e. the similarity signal points
    the right way).  The paper's absolute 0.85 cut-off is *not* asserted to
    remove anything: raw CodeBERT cosines between distinct Python programs are
    highly anisotropic, so on a fixture this small the stage legitimately
    removes nothing.
    """
    pytest.importorskip("transformers")
    import os

    model_path = os.environ.get("SEMTRANS_CODEBERT_PATH", "")
    if not os.path.exists(model_path):
        pytest.skip("codebert-base not available locally")

    import torch

    from semtrans.utils.data_utils import CodeEmbedder, filter_by_embedding

    embedder = CodeEmbedder(model_name=model_path, device="cpu", batch_size=4)
    test_samples = [_task(UNIQUE_CODE)]
    train = [_task(NEAR_DUPLICATE, "dup"), _task(UNRELATED, "unrelated")]

    reference = embedder.encode([UNIQUE_CODE])
    duplicate_similarity = float(torch.mm(embedder.encode([NEAR_DUPLICATE]), reference.T))
    unrelated_similarity = float(torch.mm(embedder.encode([UNRELATED]), reference.T))
    assert duplicate_similarity > unrelated_similarity

    kept = filter_by_embedding(train, test_samples, threshold=0.85, embedder=embedder)
    assert 0 <= len(kept) <= len(train)
    # Unrelated code must never be dropped while its duplicate is retained.
    kept_ids = {item["id"] for item in kept}
    if "unrelated" not in kept_ids:
        assert "dup" not in kept_ids


def test_centered_embeddings_are_discriminative():
    """
    Mean centring makes CodeBERT cosine usable for duplicate detection.

    Raw cosines sit above 0.9 for essentially every pair, so the paper's 0.85
    cut-off is only meaningful once the dominant mean direction is removed.
    """
    pytest.importorskip("transformers")
    import os

    model_path = os.environ.get("SEMTRANS_CODEBERT_PATH", "")
    if not os.path.exists(model_path):
        pytest.skip("codebert-base not available locally")

    import torch

    from semtrans.utils.data_utils import CodeEmbedder, filter_by_embedding

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = CodeEmbedder(model_name=model_path, device=device, batch_size=8, center=True)
    # The mean direction must come from a broad sample of code, not one program.
    embedder.fit_reference(BACKGROUND_CORPUS)

    reference = embedder.encode([UNIQUE_CODE])
    duplicate_similarity = float(torch.mm(embedder.encode([NEAR_DUPLICATE]), reference.T))
    unrelated_similarity = float(torch.mm(embedder.encode([UNRELATED]), reference.T))
    assert duplicate_similarity > unrelated_similarity

    train = [_task(NEAR_DUPLICATE, "dup"), _task(UNRELATED, "unrelated")]
    kept = filter_by_embedding(train, [_task(UNIQUE_CODE)], threshold=0.85, embedder=embedder)
    assert [item["id"] for item in kept] == ["unrelated"]


def test_fit_reference_requires_a_corpus():
    pytest.importorskip("transformers")
    import os

    model_path = os.environ.get("SEMTRANS_CODEBERT_PATH", "")
    if not os.path.exists(model_path):
        pytest.skip("codebert-base not available locally")

    from semtrans.utils.data_utils import CodeEmbedder

    embedder = CodeEmbedder(model_name=model_path, device="cpu", center=True)
    with pytest.raises(ValueError):
        embedder.fit_reference([UNIQUE_CODE])
    with pytest.raises(RuntimeError):
        embedder.encode([UNIQUE_CODE])


def test_embedding_threshold_is_respected():
    """A threshold below the observed similarity removes every sample."""
    pytest.importorskip("transformers")
    import os

    model_path = os.environ.get("SEMTRANS_CODEBERT_PATH", "")
    if not os.path.exists(model_path):
        pytest.skip("codebert-base not available locally")

    from semtrans.utils.data_utils import CodeEmbedder, filter_by_embedding

    embedder = CodeEmbedder(model_name=model_path, device="cpu", batch_size=2)
    train = [_task(NEAR_DUPLICATE, "dup"), _task(UNRELATED, "unrelated")]
    # Raw CodeBERT cosines here are ~0.97-0.99, so a 0.5 cut-off removes both.
    kept = filter_by_embedding(train, [_task(UNIQUE_CODE)], threshold=0.5, embedder=embedder)
    assert kept == []

    # And a cut-off above 1.0 (i.e. unreachable) removes nothing.
    kept = filter_by_embedding(train, [_task(UNIQUE_CODE)], threshold=1.01, embedder=embedder)
    assert len(kept) == len(train)
