"""Atomic round checkpoints and their associated metrics on local filesystems."""

import fcntl
import json
import os
import pickle
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO

import torch

CHECKPOINT_FORMAT_VERSION = 1


@contextmanager
def lock_output(directory: Path) -> Iterator[None]:
    """Hold a single-writer advisory lock for the life of a training invocation."""
    directory.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise FileExistsError(f"another process is writing run output in {directory}") from exc
        yield
    finally:
        os.close(descriptor)


def _atomic_write(path: Path, write: Callable[[BinaryIO], None]) -> None:
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.name}.", dir=path.parent, delete=False
    ) as file:
        temporary_path = Path(file.name)
        try:
            write(file)
            file.flush()
            os.fsync(file.fileno())
            file.close()
            os.replace(temporary_path, path)
            descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        finally:
            temporary_path.unlink(missing_ok=True)


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    snapshot = {**state, "format_version": CHECKPOINT_FORMAT_VERSION}
    _atomic_write(path, lambda file: torch.save(snapshot, file))


def load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        snapshot = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, RuntimeError, pickle.UnpicklingError) as exc:
        raise ValueError(f"cannot read resume checkpoint {path}") from exc

    required = {
        "config",
        "completed_rounds",
        "policy_version",
        "model",
        "optimizer",
        "reference",
        "rng_state",
        "initial_evaluation",
        "run_id",
        "metrics_bytes",
    }
    if (
        not isinstance(snapshot, dict)
        or snapshot.get("format_version") != CHECKPOINT_FORMAT_VERSION
    ):
        raise ValueError(f"incompatible resume checkpoint format in {path}")
    if missing := required - snapshot.keys():
        raise ValueError(
            f"resume checkpoint is missing required fields {', '.join(sorted(missing))}"
        )
    return snapshot


def _validate_metrics_boundary(
    file: BinaryIO, committed_bytes: int, run_id: str, completed_rounds: int
) -> None:
    file.seek(0)
    remaining = committed_bytes
    record = b""
    while remaining:
        record = file.readline(remaining)
        if not record:
            break
        remaining -= len(record)
    try:
        metric = json.loads(record)
    except ValueError:
        metric = None
    if (
        remaining
        or not record.endswith(b"\n")
        or not isinstance(metric, dict)
        or metric.get("run_id") != run_id
        or metric.get("round") != completed_rounds
    ):
        raise ValueError("resume metrics do not match the last committed round")


@contextmanager
def open_metrics(
    path: Path, committed_bytes: int, run_id: str, completed_rounds: int
) -> Iterator[BinaryIO]:
    """On restart discard bytes written after the last atomic checkpoint."""
    if not path.exists() and committed_bytes > 0:
        raise ValueError(f"resume metrics are missing from {path}")
    with path.open("r+b" if path.exists() else "xb") as file:
        size = file.seek(0, os.SEEK_END)
        if size < committed_bytes:
            raise ValueError(f"resume metrics are shorter than the committed checkpoint in {path}")
        if committed_bytes:
            _validate_metrics_boundary(file, committed_bytes, run_id, completed_rounds)
        if size > committed_bytes:
            file.truncate(committed_bytes)
        file.seek(committed_bytes)
        yield file


def append_metric(file: BinaryIO, metric: dict[str, Any]) -> int:
    file.write((json.dumps(metric, allow_nan=False) + "\n").encode("utf-8"))
    file.flush()
    os.fsync(file.fileno())
    return file.tell()


def save_summary(path: Path, summary: dict[str, Any]) -> None:
    data = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write(path, lambda file: file.write(data))
