#!/usr/bin/env python3
import argparse
import asyncio
import os
from pathlib import Path

from radical.asyncflow import WorkflowEngine

from ddsim.util import load_config
from workflows.miniapps_workflow.miniapps_workflow import MiniAppsWorkflow


async def run_replicas(replicas) -> None:
    """Run every replica to the end.  If one fails, stop the others before the
    error propagates: they share the engine, which shuts down next.

    Each replica's shutting_down is set first, so the sims its shutdown cancels
    are not taken for resource cancels and re-queued.
    """
    runs = [asyncio.ensure_future(r.start()) for r in replicas]
    try:
        done, _ = await asyncio.wait(runs, return_when=asyncio.FIRST_EXCEPTION)
    finally:
        for replica in replicas:
            replica.shutting_down.set()
        for run in runs:
            run.cancel()
        await asyncio.gather(*runs, return_exceptions=True)
    for run in done:
        if not run.cancelled() and run.exception() is not None:
            raise run.exception()


def resolve_home_dir(cfg: dict, config_file: str) -> Path:
    """The output directory as an absolute path; a relative ``home_dir`` is
    relative to the config file, so the run does not depend on the folder it is
    started from.  Default: ~/MiniApps."""
    value = cfg.get("home_dir")
    if not value:
        return Path.home() / "MiniApps"
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = Path(config_file).resolve().parent / path
    return path.resolve()


async def run_miniapps(config_file: str) -> None:
    cfg = load_config(config_file)
    workflow_class = MiniAppsWorkflow
    backend = os.environ.get("DDSIM_BACKEND", "dragon")
    num_replicas = cfg.get("num_replicas", 4)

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
    cfg["engine"] = backend

    # --- Telemetry
    telemetry = None
    if cfg.get("telemetry", True):
        telemetry_dir = cfg.get("telemetry_dir", "telemetry-output")
        if hasattr(asyncflow, "start_telemetry"):
            telemetry = await asyncflow.start_telemetry(
                resource_poll_interval=0.05,
                checkpoint_path=telemetry_dir,
            )
            print("Started Asyncflow telemetry ...")

    home_dir = resolve_home_dir(cfg, config_file)
    print(f"Outputs: {home_dir}/<replica>")

    # --- Launch replicas ---
    replicas = [
        workflow_class(
            config=cfg,
            name=f"min{i + 1}",
            asyncflow=asyncflow,
            telemetry=telemetry,
            home_dir=str(home_dir),
        )
        for i in range(num_replicas)
    ]

    try:
        await run_replicas(replicas)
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
            except Exception as e:
                print(f"Telemetry summary unavailable: {e}")
            await telemetry.stop()

        await asyncflow.shutdown()

        pending = {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}
        for t in pending:
            t.cancel()
        for t in pending:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass

    print()
    print("=" * 60)
    print("  MiniApps workflow complete — no errors.")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="run_workflow.py", description="MiniApps multi-replica workflow"
    )

    parser.add_argument(
        "--config_file",
        type=str,
        default=str(Path(__file__).parent / "config.yaml"),
        help="Path to workflow configuration file",
    )

    args = parser.parse_args()

    asyncio.run(run_miniapps(args.config_file))
