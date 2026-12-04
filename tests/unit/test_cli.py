import json

import pytest

from fluxrl.cli import main


def test_doctor_reports_actual_runtime(capsys):
    assert main(["doctor"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["torch"]
    assert isinstance(report["cuda_available"], bool)
    assert report["training_devices"] == ["cpu"]


def test_cli_trains_and_resumes_round_boundary(tmp_path, capsys):
    config = tmp_path / "config.yaml"
    config.write_text("rounds: 2\nprompts_per_round: 2\ngroup_size: 4\n")
    output = tmp_path / "run"
    assert main(["train", "--config", str(config), "--output-dir", str(output)]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["completed_rounds"] == 2
    assert (output / "checkpoint.pt").exists()
    assert (output / "summary.json").exists()
    config.write_text("rounds: 3\nprompts_per_round: 2\ngroup_size: 4\n")
    assert (
        main(
            [
                "train",
                "--config",
                str(config),
                "--output-dir",
                str(output),
                "--resume",
                str(output / "checkpoint.pt"),
            ]
        )
        == 0
    )
    second = json.loads(capsys.readouterr().out)
    assert second["completed_rounds"] == 3
    assert second["policy_version"] == 3
    assert second["run_id"] == first["run_id"]


@pytest.mark.parametrize(
    "contents",
    [
        "rounds: -1",
        "group_size: 1",
        "device: cuda",
        "learning_rate: .nan",
        "rounds: true",
        "made_up_option: 1",
        "- not-a-mapping",
        "[invalid",
    ],
)
def test_invalid_config_fails_before_creating_output(contents, tmp_path, capsys):
    config = tmp_path / "config.yaml"
    config.write_text(contents)
    output = tmp_path / "run"
    with pytest.raises(SystemExit) as error:
        main(["train", "--config", str(config), "--output-dir", str(output)])
    assert error.value.code == 2
    assert not output.exists()
    assert "error" in capsys.readouterr().err
