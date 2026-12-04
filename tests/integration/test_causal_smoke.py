import json
import subprocess
import sys

import pytest
import torch
from transformers import AutoModelForCausalLM, GPT2Config

from fluxrl.cli import main


def test_lm_smoke_updates_real_model_twice_and_preserves_existing_output(tmp_path, capsys):
    output = tmp_path / "causal-smoke"
    assert main(["lm-smoke", "--output-dir", str(output)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary == json.loads((output / "summary.json").read_text())
    assert summary["completed_rounds"] == summary["policy_version"] == 2
    assert summary["runtime"]["device"] == "cpu"
    assert summary["pretrained_weights"] is False
    assert summary["tokenizer"] == "synthetic token IDs; no text tokenizer"
    assert summary["gpu_integration_verified"] is False
    metrics = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [(row["behavior_policy_version"], row["policy_version"]) for row in metrics] == [
        (0, 1),
        (1, 2),
    ]
    assert all(row["parameter_delta_l2"] > 0 for row in metrics)
    assert all(row["completions"] == 8 and row["policy_lag"] == 0 for row in metrics)
    checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert checkpoint["kind"] == "fluxrl-causal-lm"
    assert checkpoint["policy_version"] == 2
    assert all(state["step"].item() == 2 for state in checkpoint["optimizer"]["state"].values())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(summary["seed"])
        initial = AutoModelForCausalLM.from_config(
            GPT2Config(**checkpoint["architecture"]["config"])
        )
    assert any(
        not torch.equal(value, initial.state_dict()[name])
        for name, value in checkpoint["model"].items()
    )
    existing = {path.name: path.read_bytes() for path in output.iterdir()}
    with pytest.raises(SystemExit) as error:
        main(["lm-smoke", "--output-dir", str(output)])
    assert error.value.code == 2
    assert "exists" in capsys.readouterr().err
    assert existing == {path.name: path.read_bytes() for path in output.iterdir()}


def test_optional_transformers_dependency_does_not_break_doctor(tmp_path):
    script = """
import builtins
import sys
original_import = builtins.__import__
def without_transformers(name, *args, **kwargs):
    if name == 'transformers' or name.startswith('transformers.'):
        raise ModuleNotFoundError("No module named 'transformers'", name='transformers')
    return original_import(name, *args, **kwargs)
builtins.__import__ = without_transformers
from fluxrl.cli import main
assert main(['doctor']) == 0
main(['lm-smoke', '--output-dir', sys.argv[1]])
"""
    output = tmp_path / "missing-extra"
    result = subprocess.run(
        [sys.executable, "-c", script, str(output)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 2
    assert json.loads(result.stdout)["training_devices"] == ["cpu"]
    assert "uv sync --extra llm" in result.stderr
    assert not output.exists()
