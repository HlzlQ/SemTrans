"""Tests for rebuilding the cumulative Stage III training set on resume.

The training set is cumulative across iterations, but sampling checkpoints
only store the samples collected during their own iteration. A resumed run
must rebuild the earlier iterations' samples from those checkpoints,
otherwise it silently trains on less data than an uninterrupted run.
"""

import json

from semtrans.stages.stage3_selftraining import SelfTraining


def _write_ckpt(path, iteration, rank, samples, done, size):
    state = {
        "iteration": iteration,
        "shard_size": size,
        "shard_done": done,
        "samples": samples,
        "counters": {},
    }
    path.write_text(json.dumps(state), encoding="utf-8")


def _sample(task_id, origin="direct"):
    return {"id": task_id, "source_code": "def f(): pass", "target_code": "x", "origin": origin}


def _trainer():
    trainer = SelfTraining.__new__(SelfTraining)
    trainer.training_data = []
    return trainer


def test_restore_unions_all_ranks_and_iterations(tmp_path):
    for iteration, ranks in ((1, 4), (2, 4)):
        for rank in range(ranks):
            _write_ckpt(
                tmp_path / f"semtrans_sampling_ckpt_iter{iteration}_rank{rank}.json",
                iteration,
                rank,
                [_sample(f"i{iteration}_r{rank}_t{k}") for k in range(3)],
                done=5,
                size=5,
            )
    trainer = _trainer()
    restored = trainer._restore_cumulative_samples(str(tmp_path), "semtrans", 3)
    assert restored == 24
    assert len(trainer.training_data) == 24
    ids = {sample["id"] for sample in trainer.training_data}
    assert len(ids) == 24


def test_restore_stops_before_upto_iteration(tmp_path):
    for iteration in (1, 2, 3):
        _write_ckpt(
            tmp_path / f"semtrans_sampling_ckpt_iter{iteration}_rank0.json",
            iteration,
            0,
            [_sample(f"i{iteration}_t0")],
            done=5,
            size=5,
        )
    trainer = _trainer()
    restored = trainer._restore_cumulative_samples(str(tmp_path), "semtrans", 3)
    assert restored == 2
    assert {sample["id"] for sample in trainer.training_data} == {"i1_t0", "i2_t0"}


def test_restore_warns_and_continues_with_missing_iteration(tmp_path, caplog):
    _write_ckpt(
        tmp_path / "semtrans_sampling_ckpt_iter2_rank0.json",
        2,
        0,
        [_sample("i2_t0")],
        done=5,
        size=5,
    )
    trainer = _trainer()
    with caplog.at_level("WARNING"):
        restored = trainer._restore_cumulative_samples(str(tmp_path), "semtrans", 3)
    assert restored == 1
    assert any("iteration 1" in record.message for record in caplog.records)
