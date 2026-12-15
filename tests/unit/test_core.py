"""Core: re-queue tracking, the shared replica runner, config loading, optional
workflow imports, and the launchers' shutdown order."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ddsim.ddsim_manager import DDSimManager, run_replicas
from ddsim.util import load_config

REPO = Path(__file__).resolve().parents[2]


class _Manager(DDSimManager):
    def __init__(self, fail=False):
        super().__init__(name="t")
        self.fail = fail
        self.queued = []

    async def add_sims_to_queue(self, sims):
        await asyncio.sleep(0.01)
        if self.fail:
            raise ValueError("unknown sim")
        self.queued += sims


class TestPendingRequeues:
    def test_a_sim_being_requeued_counts_as_pending_work(self):
        async def go():
            m = _Manager()
            m._requeue_later(3)
            pending_before = m.has_pending_work()  # neither registered nor queued
            await asyncio.sleep(0.05)
            return pending_before, m.has_pending_work(), m.queued

        assert asyncio.run(go()) == (True, False, [3])

    def test_a_failed_requeue_is_logged(self):
        async def go():
            m = _Manager(fail=True)
            m.logger = MagicMock()
            m._requeue_later(3)
            await asyncio.sleep(0.05)
            return m.logger.error.call_args, m.has_pending_work()

        call, pending = asyncio.run(go())
        assert "Re-queuing sim 3 failed" in call.args[0] and not pending


class _Replica:
    def __init__(self, fail=False):
        self.fail = fail
        self.shutting_down = asyncio.Event()
        self.stopped = False

    async def start(self):
        if self.fail:
            await asyncio.sleep(0)
            raise RuntimeError("boom")
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.stopped = self.shutting_down.is_set()
            raise


class TestRunReplicas:
    def test_failure_stops_the_others(self):
        replicas = [_Replica(), _Replica(fail=True), _Replica()]
        with pytest.raises(RuntimeError, match="boom"):
            asyncio.run(run_replicas(replicas))
        assert replicas[0].stopped and replicas[2].stopped

    def test_no_replicas(self):
        asyncio.run(run_replicas([]))

    @pytest.mark.parametrize("workflow", ["dummy", "ddmd", "miniapps"])
    def test_launchers_use_it(self, workflow):
        source = (
            REPO / "workflows" / f"{workflow}_workflow" / "run_workflow.py"
        ).read_text()
        assert "await run_replicas(replicas)" in source
        assert "gather(*[r.start()" not in source


class TestLoadConfig:
    def test_nested_values_are_expanded(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ROOT", "/data")
        f = tmp_path / "c.yaml"
        f.write_text("a: $ROOT/x\nb:\n  c: $ROOT/y\n  d: [$ROOT/z, 3]\n")
        assert load_config(f) == {
            "a": "/data/x",
            "b": {"c": "/data/y", "d": ["/data/z", 3]},
        }

    def test_not_a_mapping(self, tmp_path):
        f = tmp_path / "c.yaml"
        f.write_text("- a\n- b\n")
        with pytest.raises(ValueError, match="mapping"):
            load_config(f)


class TestOptionalImports:
    def test_missing_dependency_gives_none(self):
        from workflows import _optional_import

        assert _optional_import("no_such_module_xyz", "X") is None

    def test_a_bug_in_a_workflow_module_is_raised(self, tmp_path, monkeypatch):
        from workflows import _optional_import

        (tmp_path / "broken_wf.py").write_text("raise RuntimeError('bug in module')\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        with pytest.raises(RuntimeError, match="bug in module"):
            _optional_import("broken_wf", "X")
        sys.modules.pop("broken_wf", None)


def test_launcher_shuts_the_engine_down_before_telemetry(monkeypatch):
    """Stopping telemetry first made the engine emit to a closed processor."""
    pytest.importorskip("radical.asyncflow")
    from workflows.dummy_workflow import run_workflow

    order = []
    flow = MagicMock(shutdown=AsyncMock(side_effect=lambda: order.append("engine")))
    telemetry = MagicMock(stop=AsyncMock(side_effect=lambda: order.append("telemetry")))
    flow.start_telemetry = AsyncMock(return_value=telemetry)
    backends = MagicMock(ConcurrentExecutionBackend=AsyncMock(return_value="b"))
    monkeypatch.setenv("DDSIM_BACKEND", "concurrent")
    with (
        patch.dict("sys.modules", {"rhapsody.backends": backends}),
        patch.object(run_workflow, "load_config", return_value={"num_replicas": 0}),
        patch.object(
            run_workflow.WorkflowEngine, "create", AsyncMock(return_value=flow)
        ),
    ):
        asyncio.run(run_workflow.run_dummy("config.yaml"))
    assert order == ["engine", "telemetry"]


def test_miniapps_keeps_outputs_of_a_run_that_did_not_finish(tmp_path):
    pytest.importorskip("radical.asyncflow")
    from workflows.miniapps_workflow.miniapps_workflow import MiniAppsWorkflow

    wf = MiniAppsWorkflow(
        config={}, asyncflow=MagicMock(), name="m", home_dir=str(tmp_path)
    )

    async def go():
        await wf.close()  # run_workflow still True: it did not finish
        kept = wf.home_dir.exists()
        wf.run_workflow = False  # finalize_results at the end of a run
        await wf.close()
        return kept, wf.home_dir.exists()

    assert asyncio.run(go()) == (True, False)
