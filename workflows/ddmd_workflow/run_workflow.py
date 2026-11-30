#!/usr/bin/env python3
import argparse
import asyncio
import os
from pathlib import Path

from radical.asyncflow import WorkflowEngine

from ddsim.util import load_config
from workflows.ddmd_workflow.ddmd_workflow import DDMdWorkflow


async def run_ddmd(config_file: str) -> None:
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

    # --- Launch replicas ---
    replicas = [
        DDMdWorkflow(
            camp_config=config_file,
            name=f"ddmd{i + 1}",
            asyncflow=asyncflow,
        )
        for i in range(num_replicas)
    ]

    try:
        await asyncio.gather(*[r.start() for r in replicas])
    except Exception as e:
        print(f"An error occurred during workflow execution: {e}")
    finally:
        await asyncio.gather(*[r.close() for r in replicas])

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

        if telemetry:
            await telemetry.stop()
        await asyncflow.shutdown()

        pending = {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}
        if pending:
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

        pending = {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}
        if pending:
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    print()
    print("=" * 60)
    print("  MD workflow complete — no errors.")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepDriveMD workflow entry point")
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default=str(Path(__file__).parent / "config.yaml"),
        help="Path to YAML config file (default: config.yaml next to this script)",
    )
    args = parser.parse_args()
    asyncio.run(run_ddmd(args.config))
