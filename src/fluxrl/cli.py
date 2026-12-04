"""Commands for the executable CPU reference; GPU backends are not implemented."""

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import torch
import yaml

from fluxrl import __version__
from fluxrl.training.trainer import TrainConfig, train


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fluxrl", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Print observed environment; does not validate GPU backends")
    training = commands.add_parser("train", help="Train the CPU arithmetic reference policy")
    training.add_argument("--config", type=Path, required=True)
    training.add_argument("--output-dir", type=Path, help="Defaults to a new directory under runs/")
    training.add_argument("--resume", type=Path, help="Resume a FluxRL round-boundary checkpoint")
    smoke = commands.add_parser("lm-smoke", help="Run two tiny causal-LM GRPO updates on CPU")
    smoke.add_argument(
        "--output-dir", type=Path, help="Fresh directory; defaults to new runs/ path"
    )
    args = parser.parse_args(argv)
    if args.command == "doctor":
        print(
            json.dumps(
                {
                    "fluxrl": __version__,
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "machine": platform.machine(),
                    "torch": str(torch.__version__),
                    "cuda_build": torch.version.cuda,
                    "cuda_available": torch.cuda.is_available(),
                    "cuda_device_count": torch.cuda.device_count(),
                    "training_devices": ["cpu"],
                    "gpu_integration_verified": False,
                },
                indent=2,
            )
        )
        return 0
    try:
        output = args.output_dir
        if output is None:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            output = Path("runs") / f"{stamp}-{uuid4().hex[:8]}"
        if args.command == "lm-smoke":
            from fluxrl.training.causal_smoke import run_smoke

            result = run_smoke(output)
        else:
            values = yaml.safe_load(args.config.read_text())
            if not isinstance(values, dict) or any(not isinstance(key, str) for key in values):
                raise ValueError("configuration must be a YAML mapping with string keys")
            config = TrainConfig(**values)
            result = train(config, output, resume=args.resume)
    except (OSError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
