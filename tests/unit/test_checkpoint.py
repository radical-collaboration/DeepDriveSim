"""Checkpoint / restart: DDSimManager core, the workflow hooks, and SIGTERM."""

import asyncio
import json
import os
import signal
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ddsim.ddsim_manager import DDSimManager
from tests.unit.mock_manager import MockLearner


# ---------------------------------------------------------------------------
# A small workflow whose sims finish on their own, so start() can run end to
# end without asyncflow.
# ---------------------------------------------------------------------------
class CkptLearner(MockLearner):
    def __init__(self, ckpt, n_sims=6, sim_time=0.01, resume=False, **kwargs):
        super().__init__(**kwargs)
        self.resume = resume
        self.checkpoint_file = Path(ckpt)
        self.n_sims = n_sims
        self.sim_time = sim_time
        self.retrain_model = False
        self.sleep_time = 0.01
        self.submitted = []
        self.extra = 0

        def simulation(sim_inputs=None, **kw):
            self.submitted.append(sim_inputs["sim_idx"])
            return asyncio.create_task(asyncio.sleep(self.sim_time))

        self.simulation = simulation

    async def init_sim_queue(self):
        for i in range(self.n_sims):
            await self.sim_task_queue.put({"sim_idx": i})

    async def add_sims_to_queue(self, sim_ids):
        for i in sim_ids:
            await self.sim_task_queue.put({"sim_idx": i})

    async def finalize_results(self):
        if len(self.completed_sims) >= self.n_sims:
            self.run_workflow = False
            self.shutting_down.set()

    def checkpoint_state(self):
        return {"extra": self.extra}

    def restore_checkpoint_state(self, state):
        self.extra = state["extra"]


async def wait_until(predicate, timeout=5.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise TimeoutError("condition not met")
        await asyncio.sleep(0.005)


# ---------------------------------------------------------------------------
# DDSimManager core
# ---------------------------------------------------------------------------
class TestCheckpointFile:
    def test_no_checkpoint_file_means_no_write(self, tmp_path):
        m = MockLearner()
        m.save_checkpoint()  # checkpoint_file is None: nothing happens
        assert list(tmp_path.iterdir()) == []

    def test_round_trip_keeps_int_and_str_ids(self, tmp_path):
        ck = tmp_path / "ck.json"
        a = CkptLearner(ck)
        a.completed_sims = {0, 3, "config_7"}
        a.extra = 42
        a.save_checkpoint()
        assert not (tmp_path / "ck.json.tmp").exists()

        b = CkptLearner(ck, resume=True)
        assert b.load_checkpoint() is True
        assert b.completed_sims == {0, 3, "config_7"}
        assert b.extra == 42
        assert b.resumed and not b.run_finished
        assert b.resume is False  # handled; start() won't load again

    def test_file_contents(self, tmp_path):
        ck = tmp_path / "ck.json"
        a = CkptLearner(ck)
        a.completed_sims = {1}
        a.save_checkpoint()
        data = json.loads(ck.read_text())
        assert data["version"] == 1
        assert data["workflow"] == "CkptLearner"
        assert data["completed_sims"] == [1]
        assert data["finished"] is False

    def test_missing_checkpoint_starts_fresh(self, tmp_path):
        m = CkptLearner(tmp_path / "none.json", resume=True)
        assert m.load_checkpoint() is False
        assert not m.resumed
        m.logger.warning.assert_called_once()

    def test_wrong_workflow_is_refused(self, tmp_path):
        ck = tmp_path / "ck.json"
        ck.write_text(json.dumps({"version": 1, "workflow": "Other"}))
        with pytest.raises(ValueError, match="Other"):
            CkptLearner(ck, resume=True).load_checkpoint()

    def test_write_error_is_logged_not_raised(self, tmp_path):
        blocker = tmp_path / "file"
        blocker.write_text("x")
        m = CkptLearner(blocker / "ck.json")  # parent is a file
        m.save_checkpoint()
        m.logger.error.assert_called_once()

    @pytest.mark.asyncio
    async def test_drop_finished_keeps_unfinished_and_sentinel(self, tmp_path):
        m = CkptLearner(tmp_path / "ck.json")
        for i in ["a", "b", "c"]:
            await m.sim_task_queue.put({"sim_idx": i})
        await m.sim_task_queue.put(None)
        m.completed_sims = {"b"}
        m._drop_finished_from_queue()
        items = [m.sim_task_queue.get_nowait() for _ in range(m.sim_task_queue.qsize())]
        assert items == [{"sim_idx": "a"}, {"sim_idx": "c"}, None]


class TestStartAndResume:
    @pytest.mark.asyncio
    async def test_finished_run_is_marked(self, tmp_path):
        ck = tmp_path / "ck.json"
        m = CkptLearner(ck, n_sims=3)
        await m.start()
        data = json.loads(ck.read_text())
        assert data["finished"] is True
        assert sorted(data["completed_sims"]) == [0, 1, 2]

    @pytest.mark.asyncio
    async def test_stop_then_resume_skips_finished_sims(self, tmp_path):
        ck = tmp_path / "ck.json"
        # Two sims at a time; sims 0-1 finish fast, the rest hang.
        m = CkptLearner(ck, n_sims=6, max_sim_batch=2, training_cores=0)
        m.sim_time = 0.01
        run = asyncio.create_task(m.start())
        await wait_until(lambda: len(m.completed_sims) >= 2)
        m.sim_time = 60  # later sims never finish on their own
        await wait_until(lambda: len(m.registered_sims) == 2)
        run.cancel()  # what SIGTERM does
        with pytest.raises(asyncio.CancelledError):
            await run
        await asyncio.sleep(0.05)

        data = json.loads(ck.read_text())
        assert data["finished"] is False
        done = set(data["completed_sims"])
        assert len(done) >= 2

        r = CkptLearner(ck, n_sims=6, max_sim_batch=2, training_cores=0, resume=True)
        await r.start()
        assert r.resumed
        assert not (set(r.submitted) & done)  # finished sims are not re-run
        assert set(r.submitted) == set(range(6)) - done
        assert json.loads(ck.read_text())["finished"] is True

    @pytest.mark.asyncio
    async def test_resume_of_finished_run_does_nothing(self, tmp_path):
        ck = tmp_path / "ck.json"
        await CkptLearner(ck, n_sims=2).start()
        r = CkptLearner(ck, n_sims=2, resume=True)
        await r.start()
        assert r.submitted == []

    @pytest.mark.asyncio
    async def test_without_resume_old_checkpoint_is_ignored(self, tmp_path):
        ck = tmp_path / "ck.json"
        a = CkptLearner(ck, n_sims=3)
        a.completed_sims = {0, 1}
        a.save_checkpoint()
        b = CkptLearner(ck, n_sims=3)  # fresh start
        await b.start()
        assert sorted(b.submitted) == [0, 1, 2]


# ---------------------------------------------------------------------------
# SIGTERM helper
# ---------------------------------------------------------------------------
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_sigterm_cancels_main_task_and_runs_finally():
    from ddsim.util import cancel_on_sigterm

    ran = []

    async def main():
        cancel_on_sigterm()
        try:
            asyncio.get_running_loop().call_later(
                0.05, os.kill, os.getpid(), signal.SIGTERM
            )
            await asyncio.sleep(5)
        finally:
            ran.append(True)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(main())
    assert ran == [True]


def test_resume_flag():
    import argparse

    from ddsim.util import add_resume_argument

    p = argparse.ArgumentParser()
    add_resume_argument(p)
    assert p.parse_args([]).resume is False
    assert p.parse_args(["--resume"]).resume is True


# ---------------------------------------------------------------------------
# MiniApps
# ---------------------------------------------------------------------------
@pytest.fixture()
def miniapps_cfg():
    return {"total_num_sim": 4, "max_sim_batch": 2, "training_cores": 1}


def _miniapps(home, cfg, resume=False):
    pytest.importorskip("radical.asyncflow")
    from workflows.miniapps_workflow.miniapps_workflow import MiniAppsWorkflow

    return MiniAppsWorkflow(
        config=cfg,
        asyncflow=MagicMock(),
        name="m1",
        home_dir=str(home),
        resume=resume,
    )


class TestMiniApps:
    def test_fresh_run_wipes_folder(self, tmp_path, miniapps_cfg):
        (tmp_path / "m1").mkdir()
        (tmp_path / "m1" / "old.txt").write_text("x")
        w = _miniapps(tmp_path, miniapps_cfg)
        assert not (w.home_dir / "old.txt").exists()

    def test_resume_keeps_folder_and_state(self, tmp_path, miniapps_cfg):
        w = _miniapps(tmp_path, miniapps_cfg)
        (w.home_dir / "keep.txt").write_text("x")
        w.iteration, w._sims_at_last_train = 3, 2
        w.completed_sims = {0, 1}
        w.save_checkpoint()

        r = _miniapps(tmp_path, miniapps_cfg, resume=True)
        assert (r.home_dir / "keep.txt").exists()
        r.load_checkpoint()
        assert (r.iteration, r._sims_at_last_train) == (3, 2)
        assert r.completed_sims == {0, 1}

    @pytest.mark.asyncio
    async def test_close_keeps_unfinished_run(self, tmp_path, miniapps_cfg):
        w = _miniapps(tmp_path, miniapps_cfg)
        await w.close()
        assert w.home_dir.exists()
        w.run_finished = True
        await w.close()
        assert not w.home_dir.exists()


# ---------------------------------------------------------------------------
# Dummy
# ---------------------------------------------------------------------------
class TestDummy:
    def _make(self, home, resume=False):
        pytest.importorskip("radical.asyncflow")
        from workflows.dummy_workflow.dummy_workflow import DummyWorkflow

        return DummyWorkflow(
            asyncflow=MagicMock(), home_dir=home, num_inputs=3, resume=resume
        )

    def test_resume_keeps_inputs_and_state(self, tmp_path):
        w = self._make(tmp_path)
        before = {p.name: p.read_bytes() for p in w.sim_inputs_dir.iterdir()}
        w.iteration, w.retrain_model, w.training_cores = 2, False, 0
        w.save_checkpoint()

        r = self._make(tmp_path, resume=True)
        after = {p.name: p.read_bytes() for p in r.sim_inputs_dir.iterdir()}
        assert before == after
        assert (r.iteration, r.retrain_model, r.training_cores) == (2, False, 0)
        assert r.sim_batch_size == r.max_sim_batch


# ---------------------------------------------------------------------------
# DDMD: per-stage completion count and resume state
# ---------------------------------------------------------------------------
class TestDDMD:
    def _bare(self):
        from workflows.ddmd_workflow.ddmd_workflow import DDMdWorkflow

        w = DDMdWorkflow.__new__(DDMdWorkflow)
        DDSimManager.__init__(w, name="ddmd1")
        w.num_sims = 3
        w.stage_idx = 0
        w.iteration = 0
        w.experiment_config = MagicMock(max_iteration=5)
        w.sim_inputs = {}
        w._on_ready = None
        return w

    @pytest.mark.asyncio
    async def test_train_check_passes_every_stage(self):
        pytest.importorskip("pydantic_settings")
        w = self._bare()
        for stage in range(3):
            assert not await w.check_train_status()
            w.completed_sims |= {0, 1, 2}
            assert await w.check_train_status(), f"stage {stage}"
            await w.finalize_results()  # next stage: count starts again
            assert w.stage_idx == stage + 1
            assert w.completed_sims == set()

    def test_state_round_trip(self):
        pytest.importorskip("pydantic_settings")
        w = self._bare()
        w.stage_idx, w.iteration = 2, 2
        r = self._bare()
        r.restore_checkpoint_state(w.checkpoint_state())
        assert (r.stage_idx, r.iteration) == (2, 2)


# ---------------------------------------------------------------------------
# Exchange: restart copy of the replica checkpoints
# ---------------------------------------------------------------------------
@pytest.fixture()
def exchange_cls(monkeypatch):
    """Import ExchangeWorkflow without OpenMM (stub its two OpenMM modules)."""
    wf_dir = Path(__file__).resolve().parents[2] / "workflows" / "exchange_workflow"
    monkeypatch.syspath_prepend(str(wf_dir))
    monkeypatch.setitem(
        sys.modules, "exchange", types.SimpleNamespace(run_exchange=None)
    )
    monkeypatch.setitem(
        sys.modules, "simulation", types.SimpleNamespace(run_simulation=None)
    )
    monkeypatch.delitem(
        sys.modules, "workflows.exchange_workflow.exchange_workflow", raising=False
    )
    from workflows.exchange_workflow.exchange_workflow import ExchangeWorkflow

    return ExchangeWorkflow


def _exchange(cls, work_dir, resume=False):
    flow = MagicMock()
    flow.function_task = lambda f: f
    cfg = {
        "input": str(work_dir / "in"),
        "work_dir": str(work_dir),
        "gro_files": ["a.gro", "b.gro"],
        "temperatures": [300, 320],
        "tasks": {"MD": {}},
        "max_exchange_cycles": 5,
    }
    return cls(config=cfg, asyncflow=flow, resume=resume)


class TestExchange:
    def test_restart_copy_and_resume(self, tmp_path, exchange_cls):
        w = _exchange(exchange_cls, tmp_path)
        assert w.start_cycle == 0
        for rid in (0, 1):
            (tmp_path / f"checkpoint_{rid:04d}.chk").write_text(f"after-ex1-{rid}")
        w._save_restart_copy(2)
        for rid in (0, 1):
            (tmp_path / f"checkpoint_{rid:04d}.chk").write_text(f"after-ex2-{rid}")
        w._save_restart_copy(3)
        assert [p.name for p in (tmp_path / "restart").iterdir()] == ["cycle_0003"]

        # The stopped run: replica 0 already overwrote its file in window 3,
        # and left signals for cycles 2 and 3.
        (tmp_path / "checkpoint_0000.chk").write_text("half-of-window-3")
        for name in ("ready_0000_0002", "ready_0000_0003", "resume_0001_0003"):
            (tmp_path / f"{name}.signal").touch()

        r = _exchange(exchange_cls, tmp_path, resume=True)
        assert r.start_cycle == 3
        assert (tmp_path / "checkpoint_0000.chk").read_text() == "after-ex2-0"
        assert (tmp_path / "checkpoint_0001.chk").read_text() == "after-ex2-1"
        signals = sorted(p.stem for p in tmp_path.glob("*.signal"))
        assert signals == ["ready_0000_0002"]

    def test_resume_before_first_exchange_starts_at_zero(self, tmp_path, exchange_cls):
        w = _exchange(exchange_cls, tmp_path)
        w.save_checkpoint()
        r = _exchange(exchange_cls, tmp_path, resume=True)
        assert r.start_cycle == 0

    def test_missing_restart_copy_is_an_error(self, tmp_path, exchange_cls):
        w = _exchange(exchange_cls, tmp_path)
        w._next_cycle = 2
        w.save_checkpoint()
        with pytest.raises(FileNotFoundError):
            _exchange(exchange_cls, tmp_path, resume=True)
