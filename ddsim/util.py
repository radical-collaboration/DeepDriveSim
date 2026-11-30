"""Config loading utility for DeepDriveSim workflows."""

import asyncio
import os
import signal
from pathlib import Path

import yaml


def load_config(config_file: str) -> dict:
    """Load a YAML config file, expanding environment variables in string values."""
    path = Path(config_file)
    if path.exists():
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        return {
            k: os.path.expandvars(v) if isinstance(v, str) else v
            for k, v in raw.items()
        }
    return {}


def cancel_on_sigterm() -> None:
    """Make SIGTERM cancel the running task instead of killing the process.

    Slurm sends SIGTERM on ``scancel`` and at the time limit.  By default
    Python then exits at once and no ``finally`` block runs.  Cancelling the
    main task instead lets the workflows stop their sims and write their
    checkpoint, so the run can go on with ``--resume``.

    Call it from the coroutine passed to ``asyncio.run``.
    """
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    if task is None:
        return
    try:
        loop.add_signal_handler(signal.SIGTERM, task.cancel)
    except (NotImplementedError, RuntimeError, ValueError):
        # Not supported here (Windows, or not the main thread).
        pass


def add_resume_argument(parser) -> None:
    """Add the --resume flag shared by the workflow runners."""
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue the run from its checkpoint (finished sims are skipped). "
        "Without it the run starts fresh.",
    )
