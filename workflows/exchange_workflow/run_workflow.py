#!/usr/bin/env python3
import argparse
import asyncio
import os
from pathlib import Path

from radical.asyncflow import WorkflowEngine

from ddsim.util import load_config
from workflows.exchange_workflow.exchange_workflow import ExchangeWorkflow


def _resolve_paths(cfg: dict, config_file: str) -> dict:
    """Make relative input / work_dir / gromacs_top_dir paths relative to the
    config file, so the workflow runs from any directory."""
    base = Path(config_file).resolve().parent
    for key in ("input", "work_dir", "gromacs_top_dir"):
        value = cfg.get(key)
        if value and not Path(value).expanduser().is_absolute():
            cfg[key] = str(base / value)
        elif value:
            cfg[key] = str(Path(value).expanduser())
    return cfg


async def run_exchange(config_file: str) -> None:
    cfg = _resolve_paths(load_config(config_file), config_file)
    backend = os.environ.get("DDSIM_BACKEND", "dragon")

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

    # The backend actually in use (after the Dragon -> Concurrent fallback), for
    # subprocesses that check it, e.g. the LOF agent (agents/lof/lof.py).
    os.environ["DDSIM_BACKEND"] = backend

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

    workflow = ExchangeWorkflow(
        config=cfg,
        asyncflow=asyncflow,
    )

    try:
        await workflow.start()
    finally:
        # ExchangeWorkflow.close() calls asyncflow.shutdown() internally: the
        # engine first, then telemetry ("Processor is already shutdown").
        await workflow.close()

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="run_workflow.py", description="Exchange workflow entry point"
    )

    parser.add_argument(
        "--config_file",
        type=str,
        default=str(Path(__file__).parent / "config.yaml"),
        help="Path to workflow config file (default: config.yaml next to this script)",
    )

    args = parser.parse_args()

    asyncio.run(run_exchange(args.config_file))
