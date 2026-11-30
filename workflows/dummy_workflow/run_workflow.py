#!/usr/bin/env python3
import argparse
import asyncio
import os
from pathlib import Path

from radical.asyncflow import WorkflowEngine

from ddsim.util import add_resume_argument, cancel_on_sigterm, load_config
from workflows.dummy_workflow.dummy_workflow import DummyWorkflow


async def run_dummy(config_file: str, resume: bool = False) -> None:
    # SIGTERM (scancel, time limit) stops the run cleanly and writes the
    # checkpoint; continue it with --resume.
    cancel_on_sigterm()
    cfg = load_config(config_file)
    backend = os.environ.get("DDSIM_BACKEND", "dragon")
    num_replicas = cfg.get("num_replicas", 1)

    # --- Build backend and asyncflow ---
    if backend == "dragon":
        try:
            from rhapsody.backends import DragonExecutionBackend

            engine_dragon = await DragonExecutionBackend()
            asyncflow = await WorkflowEngine.create(engine_dragon)
        except ImportError:
            backend = "concurrent"

    if backend != "dragon":
        from rhapsody.backends import ConcurrentExecutionBackend

        engine_concurrent = await ConcurrentExecutionBackend()
        asyncflow = await WorkflowEngine.create(engine_concurrent)

    # --- Telemetry
    telemetry = None
    if cfg.get("telemetry", True):
        telemetry_dir = cfg.get("telemetry_dir", "telemetry-output")
        if hasattr(asyncflow, "start_telemetry"):
            telemetry = await asyncflow.start_telemetry(
                resource_poll_interval=0.5,
                checkpoint_path=telemetry_dir,
            )
            print("Started Asyncflow telemetry ...")

    # Use campaign replica_id when available; fall back to PID for standalone runs.
    replica_id = cfg.get("replica_id", "")
    _base = replica_id.replace("_", "") if replica_id else f"dummy{os.getpid()}"
    # Resolve to an absolute path so Dragon subprocesses (simulation.py,
    # predict.py) find the same directory regardless of their working dir.
    _raw_home = Path(cfg.get("home_dir", Path.home() / "DDSim"))
    home_dir = _raw_home.expanduser().resolve() / _base

    def _replica_name(i: int) -> str:
        if num_replicas == 1:
            return _base
        return f"{_base}_{i + 1}"

    # --- Launch replicas ---
    replicas = [
        DummyWorkflow(
            config=cfg,
            name=_replica_name(i),
            asyncflow=asyncflow,
            home_dir=str(home_dir),
            resume=resume,
        )
        for i in range(num_replicas)
    ]

    try:
        await asyncio.gather(*[r.start() for r in replicas])
    finally:
        await asyncio.gather(*[r.close() for r in replicas])

        if telemetry is not None:
            try:
                summary = telemetry.summary()
                print(f"Tasks — {summary['tasks']}")
                if summary.get("duration"):
                    d = summary["duration"]
                    print(
                        f"Mean task time: {d['mean_seconds']:.2f} s  "
                        f"Max: {d['max_seconds']:.2f} s"
                    )
            except Exception:
                pass
            await telemetry.stop()

        await asyncflow.shutdown()

        pending = {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}
        if pending:
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    print()
    print("=" * 60)
    print("  Dummy workflow complete — no errors.")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="run_workflow.py", description="Dummy DDSim workflow"
    )

    parser.add_argument(
        "--config_file",
        type=str,
        default="config.yaml",
        help="Path to workflow config file",
    )

    add_resume_argument(parser)
    args = parser.parse_args()
    if not Path(args.config_file).exists():
        parser.error(f"Config file not found: {args.config_file}")

    asyncio.run(run_dummy(args.config_file, resume=args.resume))
