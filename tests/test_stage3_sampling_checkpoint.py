"""Regression tests for Stage III intra-iteration sampling checkpoints.

A full sampling round takes ~10 hours at paper scale; several crashes each
discarded nearly a full round. The checkpoint mechanism persists per-rank
progress every 25 tasks so a restart resumes instead of re-sampling the
whole shard. Tasks are matched by id (not position) because the task pool
is rebuilt on every start and reference-validation timeouts make it drift
slightly between runs.
"""

import json

from semtrans.stages.stage3_selftraining import SelfTraining


def _trainer(processed=None):
    trainer = SelfTraining.__new__(SelfTraining)
    trainer.seed = 42
    trainer.t_low = 0.2
    trainer.reconstruct_rationale = True
    trainer.training_data = []
    trainer.history = []
    trainer._rejected_incomplete = 0
    trainer._reset_cost_counters()

    def direct_attempt(task):
        if processed is not None:
            processed.append(task["id"])
        return {"r_exec": "", "r_plan": "", "target_code": "class Solution {}"}

    trainer.direct_attempt = direct_attempt
    trainer.diversified_exploration = lambda task: None
    trainer._translate = lambda source, temperature: []
    trainer.iterative_repair = lambda task, code: None
    trainer.make_training_sample = lambda task_id, source, r_exec, r_plan, target, origin: {
        "id": task_id,
        "source_code": source,
        "target_code": target,
        "origin": origin,
    }
    return trainer


def _tasks(ids):
    return [{"id": task_id, "source_code": "def f(): pass"} for task_id in ids]


def _sample(task_id, origin="direct"):
    return {"id": task_id, "source_code": "def f(): pass", "target_code": "x", "origin": origin}


def _write_ckpt(
    path,
    iteration=1,
    processed=None,
    unsolved=None,
    counters=None,
    legacy=False,
):
    processed = list(processed or [])
    unsolved = list(unsolved or [])
    samples = [_sample(task_id) for task_id in processed if task_id not in unsolved]
    state = {
        "iteration": iteration,
        "shard_size": len(processed),
        "shard_done": len(processed),
        "samples": samples,
        "solved_direct": len(samples),
        "solved_exploration": 0,
        "solved_repair": 0,
        "unsolved": len(unsolved),
        "reconstructions": 0,
        "rejected_incomplete_reasoning": 0,
        "counters": counters
        or {
            "generation_calls": 100,
            "generation_sequences": 120,
            "generation_seconds": 10.5,
            "verification_calls": 40,
            "verification_seconds": 5.5,
        },
    }
    if not legacy:
        state["processed_ids"] = processed
        state["unsolved_ids"] = unsolved
    path.write_text(json.dumps(state), encoding="utf-8")


def _read(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def test_fresh_run_writes_final_checkpoint(tmp_path):
    ckpt = tmp_path / "ckpt.json"
    trainer = _trainer()
    stats = trainer.run_iteration(_tasks([f"t{i}" for i in range(60)]), 1, checkpoint_path=str(ckpt))
    assert stats.solved_direct == 60
    state = _read(ckpt)
    assert state["shard_done"] == 60
    assert len(state["samples"]) == 60
    assert state["processed_ids"] == [f"t{i}" for i in range(60)]
    assert state["unsolved_ids"] == []


def test_resume_skips_processed_ids_and_restores_state(tmp_path):
    ckpt = tmp_path / "ckpt.json"
    _write_ckpt(ckpt, processed=[f"t{i}" for i in range(40)])
    processed = []
    trainer = _trainer(processed=processed)
    stats = trainer.run_iteration(
        _tasks([f"t{i}" for i in range(60)]), 1, checkpoint_path=str(ckpt), resume_sampling=True
    )
    assert processed == [f"t{i}" for i in range(40, 60)]
    assert stats.solved_direct == 60
    assert stats.generation_calls == 100
    assert stats.generation_seconds == 10.5
    assert len(trainer.training_data) == 60
    state = _read(ckpt)
    assert state["shard_done"] == 60
    assert len(state["samples"]) == 60


def test_resume_tolerates_task_pool_drift(tmp_path):
    # Previous attempt processed t0..t59 (40 solved, 20 unsolved); the
    # rebuilt pool assigns this rank t20..t79 instead.
    ckpt = tmp_path / "ckpt.json"
    _write_ckpt(
        ckpt,
        processed=[f"t{i}" for i in range(60)],
        unsolved=[f"t{i}" for i in range(40, 60)],
    )
    processed = []
    trainer = _trainer(processed=processed)
    stats = trainer.run_iteration(
        _tasks([f"t{i}" for i in range(20, 80)]),
        1,
        checkpoint_path=str(ckpt),
        resume_sampling=True,
    )
    # Only the tasks new to this shard are sampled.
    assert processed == [f"t{i}" for i in range(60, 80)]
    # Restored: 20 solved samples (t20..t39) + 20 unsolved (t40..t59).
    assert stats.solved_direct == 20 + 20
    assert stats.unsolved == 20
    # Counters scale by the retained fraction (40/60).
    assert stats.generation_calls == 66
    assert len(trainer.training_data) == 40


def test_legacy_checkpoint_without_ids_warns_and_resamples_unsolved(tmp_path, caplog):
    ckpt = tmp_path / "ckpt.json"
    _write_ckpt(ckpt, processed=[f"t{i}" for i in range(40)], legacy=True)
    processed = []
    trainer = _trainer(processed=processed)
    with caplog.at_level("WARNING"):
        trainer.run_iteration(
            _tasks([f"t{i}" for i in range(60)]),
            1,
            checkpoint_path=str(ckpt),
            resume_sampling=True,
        )
    assert any("older format" in record.message for record in caplog.records)
    assert processed == [f"t{i}" for i in range(40, 60)]


def test_stale_iteration_checkpoint_is_ignored(tmp_path):
    ckpt = tmp_path / "ckpt.json"
    _write_ckpt(ckpt, iteration=2, processed=[f"t{i}" for i in range(55)])
    processed = []
    trainer = _trainer(processed=processed)
    stats = trainer.run_iteration(
        _tasks([f"t{i}" for i in range(60)]), 1, checkpoint_path=str(ckpt), resume_sampling=True
    )
    assert len(processed) == 60
    assert stats.solved_direct == 60


def test_fresh_run_removes_stale_checkpoint_file(tmp_path):
    ckpt = tmp_path / "ckpt.json"
    _write_ckpt(ckpt, processed=[f"t{i}" for i in range(30)])
    trainer = _trainer()
    trainer.run_iteration(
        _tasks([f"t{i}" for i in range(60)]), 1, checkpoint_path=str(ckpt), resume_sampling=False
    )
    state = _read(ckpt)
    # The stale file is replaced by this run's own final state.
    assert state["shard_done"] == 60
    assert len(state["samples"]) == 60
