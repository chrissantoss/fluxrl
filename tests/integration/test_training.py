import json
import math
from dataclasses import replace

import pytest
import torch

from fluxrl.training.trainer import TrainConfig, train


def _metrics(output_dir):
    return [json.loads(line) for line in (output_dir / "metrics.jsonl").read_text().splitlines()]


def _checkpoint(output_dir):
    return torch.load(output_dir / "checkpoint.pt", map_location="cpu", weights_only=True)


def _assert_same_state(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_same_state(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right, strict=True):
            _assert_same_state(left_item, right_item)
    else:
        assert left == right


def test_cpu_grpo_improves_full_training_task_reward(tmp_path):
    result = train(TrainConfig(), tmp_path)
    initial = result["initial_evaluation"]
    final = result["final_evaluation"]

    assert initial["scope"] == final["scope"] == "training_task"
    assert initial["prompt_count"] == final["prompt_count"] == 16
    assert 0.06 < initial["expected_reward"] < 0.16
    assert 0.75 < final["expected_reward"] <= 1
    assert 0.8 < final["greedy_accuracy"] <= 1
    assert result["trained_tokens"] == 80 * 8 * 16
    assert result["runtime"]["device"] == "cpu"
    assert json.loads((tmp_path / "summary.json").read_text()) == result


def test_round_metrics_record_successful_zero_lag_updates(tmp_path):
    result = train(TrainConfig(rounds=4), tmp_path)
    metrics = _metrics(tmp_path)

    assert [row["round"] for row in metrics] == [1, 2, 3, 4]
    assert [row["behavior_policy_version"] for row in metrics] == [0, 1, 2, 3]
    assert [row["policy_version"] for row in metrics] == [1, 2, 3, 4]
    assert [row["policy_lag"] for row in metrics] == [0, 0, 0, 0]
    assert [row["trained_tokens"] for row in metrics] == [128, 128, 128, 128]
    assert all(row["run_id"] == result["run_id"] for row in metrics)
    assert all(math.isfinite(row["loss"]) and 0 <= row["sampled_reward"] <= 1 for row in metrics)
    timestamps = [row["timestamp_monotonic"] for row in metrics]
    assert timestamps == sorted(timestamps)
    assert result["policy_version"] == 4


def test_reference_parameters_are_frozen_across_updates(tmp_path):
    config = TrainConfig(rounds=1, beta=0.2)
    train(config, tmp_path)
    first = _checkpoint(tmp_path)
    train(replace(config, rounds=20), tmp_path, resume=tmp_path / "checkpoint.pt")
    last = _checkpoint(tmp_path)

    assert first["reference"]
    _assert_same_state(first["reference"], last["reference"])
    assert any(
        not torch.equal(parameter, last["reference"][name])
        for name, parameter in last["model"].items()
    )


def test_zero_kl_omits_frozen_reference(tmp_path):
    train(TrainConfig(rounds=1, beta=0), tmp_path)
    assert _checkpoint(tmp_path)["reference"] is None


def test_resume_matches_uninterrupted_updates_and_rng(tmp_path):
    uninterrupted_dir = tmp_path / "uninterrupted"
    resumed_dir = tmp_path / "resumed"
    full_config = TrainConfig(rounds=16, seed=19)
    uninterrupted = train(full_config, uninterrupted_dir)
    partial = train(replace(full_config, rounds=7), resumed_dir)
    resumed = train(full_config, resumed_dir, resume=resumed_dir / "checkpoint.pt")

    assert partial["run_id"] == resumed["run_id"]
    for key in ("initial_evaluation", "final_evaluation", "completed_rounds", "trained_tokens"):
        assert uninterrupted[key] == resumed[key]
    for key in ("model", "optimizer", "reference", "rng_state"):
        _assert_same_state(_checkpoint(uninterrupted_dir)[key], _checkpoint(resumed_dir)[key])
    left = _metrics(uninterrupted_dir)
    right = _metrics(resumed_dir)
    assert len(left) == len(right) == 16
    for left_row, right_row in zip(left, right, strict=True):
        for key in left_row.keys() - {"run_id", "timestamp_monotonic"}:
            assert left_row[key] == right_row[key]


def test_external_checkpoint_continues_in_new_directory(tmp_path):
    source_dir = tmp_path / "source"
    target_dir = tmp_path / "target"
    config = TrainConfig(rounds=2)
    source = train(config, source_dir)
    resumed = train(
        replace(config, rounds=4),
        target_dir,
        resume=source_dir / "checkpoint.pt",
    )

    assert source["run_id"] == resumed["run_id"]
    assert source["initial_evaluation"] == resumed["initial_evaluation"]
    assert resumed["trained_tokens"] == 512
    assert [row["round"] for row in _metrics(target_dir)] == [3, 4]
    assert [row["round"] for row in _metrics(source_dir)] == [1, 2]


def test_resume_discards_metrics_after_last_committed_round(tmp_path):
    config = TrainConfig(rounds=2)
    train(config, tmp_path)
    before = _metrics(tmp_path)
    with (tmp_path / "metrics.jsonl").open("ab") as metrics:
        metrics.write(b'{"round":3,"partial')

    train(replace(config, rounds=3), tmp_path, resume=tmp_path / "checkpoint.pt")

    after = _metrics(tmp_path)
    assert after[:2] == before
    assert [row["round"] for row in after] == [1, 2, 3]


def test_resume_rejects_metrics_from_another_run(tmp_path):
    config = TrainConfig(rounds=2)
    result = train(config, tmp_path)
    metrics = tmp_path / "metrics.jsonl"
    foreign_log = metrics.read_bytes().replace(result["run_id"].encode(), b"x" * 32)
    metrics.write_bytes(foreign_log)

    with pytest.raises(ValueError, match="resume metrics"):
        train(replace(config, rounds=3), tmp_path, resume=tmp_path / "checkpoint.pt")
    assert metrics.read_bytes() == foreign_log


def test_existing_run_rejects_fresh_training(tmp_path):
    config = TrainConfig(rounds=2)
    train(config, tmp_path)
    before = (tmp_path / "checkpoint.pt").read_bytes()
    with pytest.raises(FileExistsError):
        train(config, tmp_path)
    assert (tmp_path / "checkpoint.pt").read_bytes() == before


@pytest.mark.parametrize("change", [{"seed": 0}, {"hidden_size": 8}, {"rounds": 1}])
def test_resume_rejects_incompatible_configuration(tmp_path, change):
    source_dir = tmp_path / "source"
    destination = tmp_path / "target"
    config = TrainConfig(rounds=2)
    train(config, source_dir)

    with pytest.raises(ValueError, match="resume"):
        train(replace(config, **change), destination, resume=source_dir / "checkpoint.pt")
    assert not destination.exists()


@pytest.mark.parametrize("version", [None, 10, True, 1.0, -1])
def test_resume_rejects_inconsistent_checkpoint_policy_version(tmp_path, version):
    source = tmp_path / "source"
    destination = tmp_path / "target"
    config = TrainConfig(rounds=2)
    train(config, source)
    snapshot = _checkpoint(source)
    snapshot["completed_rounds"] = 1
    if version is None:
        del snapshot["policy_version"]
    else:
        snapshot["policy_version"] = version
    torch.save(snapshot, source / "checkpoint.pt")

    with pytest.raises(ValueError, match="resume.*policy_version"):
        train(config, destination, resume=source / "checkpoint.pt")
    assert not destination.exists()


@pytest.mark.parametrize("change", [{"seed": True}, {"rounds": 1}])
def test_resume_rejects_invalid_stored_configuration(tmp_path, change):
    source = tmp_path / "source"
    destination = tmp_path / "target"
    config = TrainConfig(rounds=2, seed=1)
    train(config, source)
    snapshot = _checkpoint(source)
    snapshot["config"].update(change)
    torch.save(snapshot, source / "checkpoint.pt")

    with pytest.raises(ValueError, match="resume.*configuration"):
        train(config, destination, resume=source / "checkpoint.pt")
    assert not destination.exists()


def test_resume_reports_unrestorable_optimizer_state_as_value_error(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "target"
    config = TrainConfig(rounds=2)
    train(config, source)
    snapshot = _checkpoint(source)
    snapshot["optimizer"] = {}
    torch.save(snapshot, source / "checkpoint.pt")

    with pytest.raises(ValueError, match="resume.*training state"):
        train(config, destination, resume=source / "checkpoint.pt")
    assert not (destination / "checkpoint.pt").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", -1),
        ("rounds", True),
        ("prompts_per_round", 0),
        ("group_size", 1),
        ("hidden_size", 0),
        ("max_operand", 5),
        ("torch_threads", 0),
        ("learning_rate", float("nan")),
        ("beta", float("inf")),
        ("clip_epsilon", 1.1),
        ("device", "cuda"),
    ],
)
def test_config_rejects_invalid_values(field, value):
    with pytest.raises(ValueError, match=field):
        TrainConfig(**{field: value})
