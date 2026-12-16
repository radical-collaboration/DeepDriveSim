#!/usr/bin/env python3
import argparse
import asyncio
import os
import sys
from pathlib import Path

from radical.asyncflow import WorkflowEngine

from ddsim.ddsim_manager import run_replicas
from ddsim.util import load_config
from workflows.miniapps_workflow.miniapps_workflow import MiniAppsWorkflow


def run_report(replicas) -> tuple[str, int]:
    """The per-replica sim counts and the run's exit code: 1 when sims failed and
    none completed, else 0.  Printed, not logged: Dragon hides the logger."""
    header = ("replica", "completed", "ran to end", "killed", "failed")
    rows, totals = [], [0, 0, 0, 0]
    for r in replicas:
        done, ran = len(r.completed_sims), len(r.finished_sims)
        counts = [done, ran, done - ran, len(r.failed_sims)]
        totals = [a + b for a, b in zip(totals, counts, strict=True)]
        rows.append([r.name, *counts])
    rows.append(["total", *totals])
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows, strict=True)]

    def line(row):
        first = str(row[0]).ljust(widths[0])
        rest = (str(x).rjust(w) for x, w in zip(row[1:], widths[1:], strict=True))
        return "  ".join([first, *rest])

    completed, failed = totals[0], totals[3]
    if failed and not completed:
        result, code = f"FAILED: all {failed} sim(s) failed on every attempt", 1
    elif failed:
        result, code = f"{failed} sim(s) failed on every attempt", 0
    else:
        result, code = "OK", 0
    text = "\n".join(
        [
            "MiniApps run report",
            line(header),
            *(line(r) for r in rows),
            f"result: {result}",
        ]
    )
    return text, code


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


async def run_miniapps(config_file: str) -> int:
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
        report, exit_code = run_report(replicas)
        print(f"\n{report}", flush=True)

        # the engine first: stopping telemetry while it still runs makes it
        # emit to a closed processor ("Processor is already shutdown")
        await asyncflow.shutdown()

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

        pending = {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}
        for t in pending:
            t.cancel()
        for t in pending:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass

    n_failed = sum(len(r.failed_sims) for r in replicas)
    if n_failed:
        verdict = f"MiniApps workflow finished with {n_failed} failed sim(s)."
    else:
        verdict = "MiniApps workflow complete — no errors."
    print()
    print("=" * 60)
    print(f"  {verdict}")
    print("=" * 60)
    return exit_code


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

    sys.exit(asyncio.run(run_miniapps(args.config_file)))
