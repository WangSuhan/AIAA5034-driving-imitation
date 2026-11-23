"""Check job coverage and baseline-layout compatibility without running training."""
from collections import Counter
import json

import pytest

from flow_study.references import baseline_checkpoint, teacher_training_steps
from flow_study.run import assign_gpu_jobs


@pytest.mark.parametrize("gpu_count", [1, 2, 3, 7])
def test_every_configured_seed_runs_once_for_any_gpu_count(gpu_count):
    config = {"seeds": [0, 1, 2], "additional_multimodal_seeds": [3, 4]}
    gpu_ids = [str(index) for index in range(gpu_count)]

    queues = assign_gpu_jobs(config, gpu_ids)
    scheduled = Counter(job for _, jobs in queues for job in jobs)

    assert scheduled == Counter({
        (0, False): 1, (1, False): 1, (2, False): 1,
        (3, True): 1, (4, True): 1,
    })
    assert all(gpu in gpu_ids for gpu, _ in queues)
    assert all(jobs for _, jobs in queues)
    queue_lengths = {gpu: len(jobs) for gpu, jobs in queues}
    lengths = [queue_lengths.get(gpu, 0) for gpu in gpu_ids]
    assert max(lengths) - min(lengths) <= 1


def test_dispatch_uses_configured_seed_values():
    queues = assign_gpu_jobs(
        {"seeds": [17, 5], "additional_multimodal_seeds": [29]}, [" 4 "])
    assert queues == [("4", [(17, False), (5, False), (29, True)])]


def test_normal_seeds_can_run_without_extra_seeds():
    assert assign_gpu_jobs({"seeds": [7]}, ["0"]) == [("0", [(7, False)])]


@pytest.mark.parametrize("gpu_ids", [[], [""], ["0", ""], ["0", "0"]])
def test_invalid_gpu_selection_is_rejected(gpu_ids):
    with pytest.raises(ValueError, match="GPU"):
        assign_gpu_jobs({"seeds": [0]}, gpu_ids)


def test_empty_training_schedule_is_rejected():
    with pytest.raises(ValueError, match="No training seeds"):
        assign_gpu_jobs({"seeds": []}, ["0"])


def test_baseline_lookup_accepts_sequential_output(tmp_path):
    checkpoint = tmp_path / "gail_n2_seed1" / "policy.zip"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"fixture")
    assert baseline_checkpoint(tmp_path, budget=2, seed=1) == checkpoint


def test_baseline_lookup_preserves_parallel_layout_precedence(tmp_path):
    flat = tmp_path / "gail_n2_seed1" / "policy.zip"
    nested = tmp_path / "seed_1" / "gail_n2_seed1" / "policy.zip"
    for checkpoint in (flat, nested):
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"fixture")
    assert baseline_checkpoint(tmp_path, budget=2, seed=1) == nested


def test_baseline_lookup_reports_both_missing_locations(tmp_path):
    with pytest.raises(FileNotFoundError) as exc:
        baseline_checkpoint(tmp_path, budget=4, seed=2)
    assert str(tmp_path / "seed_2" / "gail_n4_seed2" / "policy.zip") in str(exc.value)
    assert str(tmp_path / "gail_n4_seed2" / "policy.zip") in str(exc.value)


@pytest.mark.parametrize("steps", [151552, 200704])
def test_teacher_budget_comes_from_gated_validation_record(tmp_path, steps):
    (tmp_path / "validation.json").write_text(json.dumps({
        "quality_gate_passed": True, "training_steps": steps,
    }))
    assert teacher_training_steps(tmp_path / "expert.zip") == steps


def test_teacher_budget_rejects_unpassed_quality_gate(tmp_path):
    (tmp_path / "validation.json").write_text(json.dumps({
        "quality_gate_passed": False, "training_steps": 200704,
    }))
    with pytest.raises(ValueError, match="quality gate"):
        teacher_training_steps(tmp_path / "expert.zip")


@pytest.mark.parametrize("steps", [None, 0, -1, True, "200704"])
def test_teacher_budget_rejects_invalid_training_steps(tmp_path, steps):
    (tmp_path / "validation.json").write_text(json.dumps({
        "quality_gate_passed": True, "training_steps": steps,
    }))
    with pytest.raises(ValueError, match="training_steps"):
        teacher_training_steps(tmp_path / "expert.zip")
