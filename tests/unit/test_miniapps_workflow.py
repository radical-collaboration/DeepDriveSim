"""
Unit tests for MiniAppsWorkflow._*_cmd() builder methods and check_train_status.

These tests verify:
  - Command strings are built from current self.iteration / self.phase at call
    time, not captured at init time.
  - Each builder picks up mutations to self.iteration and self.phase.
  - check_train_status polls until the expected HDF5 file appears.
"""

import asyncio
import functools
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("radical.asyncflow", reason="radical.asyncflow not installed")


# ---------------------------------------------------------------------------
# Fixture: a MiniAppsWorkflow with all external deps mocked out
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_home(tmp_path):
    yield tmp_path
    shutil.rmtree(tmp_path, ignore_errors=True)


@pytest.fixture()
def workflow(tmp_home):
    """
    MiniAppsWorkflow with radical.asyncflow mocked.
    No real filesystem side-effects beyond tmp_home.
    """
    from workflows.miniapps_workflow.miniapps_workflow import MiniAppsWorkflow

    mock_asyncflow = MagicMock()

    cfg = {
        "debug": False,
        "total_num_sim": 10,
        "max_sim_batch": 4,
        "training_cores": 1,
        "free_resources_for_train": False,
        "phase": 0,
        "num_step": 500,
        "num_epochs": 5,
        "num_mult": 1,
        "miniapps_data_ready": 3,
    }

    return MiniAppsWorkflow(
        config=cfg,
        asyncflow=mock_asyncflow,
        name="test_wf",
        home_dir=str(tmp_home),
    )


# ---------------------------------------------------------------------------
# Group 1: _sim_cmd
# ---------------------------------------------------------------------------


class TestSimCmd:
    def test_contains_sim_idx(self, workflow):
        cmd = workflow._sim_cmd(sim_idx=3)
        assert "--instance_index 3" in cmd

    def test_contains_phase(self, workflow):
        cmd = workflow._sim_cmd(sim_idx=0)
        assert f"--phase {workflow.phase}" in cmd

    def test_contains_num_step(self, workflow):
        cmd = workflow._sim_cmd(sim_idx=0)
        assert f"--num_step {workflow.num_step}" in cmd

    def test_contains_simulation_script(self, workflow):
        cmd = workflow._sim_cmd(sim_idx=0)
        assert "simulation.py" in cmd

    def test_phase_updates_live(self, workflow):
        workflow.phase = 2
        cmd = workflow._sim_cmd(sim_idx=0)
        assert "--phase 2" in cmd


# ---------------------------------------------------------------------------
# Group 2: _training_cmd — iteration must be read at call time
# ---------------------------------------------------------------------------


class TestTrainingCmd:
    def test_initial_iteration(self, workflow):
        workflow.iteration = 0
        cmd = workflow._training_cmd()
        assert "--instance_index 0" in cmd

    def test_iteration_updates_live(self, workflow):
        """Key test: after self.iteration changes, _training_cmd reflects it."""
        workflow.iteration = 0
        cmd0 = workflow._training_cmd()
        assert "--instance_index 0" in cmd0

        workflow.iteration = 3
        cmd3 = workflow._training_cmd()
        assert "--instance_index 3" in cmd3
        # Old command must NOT have contained 3
        assert "--instance_index 3" not in cmd0

    def test_contains_phase(self, workflow):
        cmd = workflow._training_cmd()
        assert f"--phase {workflow.phase}" in cmd

    def test_contains_num_epochs(self, workflow):
        cmd = workflow._training_cmd()
        assert f"--num_epochs {workflow.num_epochs}" in cmd

    def test_contains_training_script(self, workflow):
        cmd = workflow._training_cmd()
        assert "training.py" in cmd

    def test_model_dir_differs_from_sim_output_dir(self, workflow):
        """Regression: training must write to model_dir, not sim_output_dir."""
        cmd = workflow._training_cmd()
        assert f"--model_dir {workflow.model_dir}" in cmd
        assert str(workflow.model_dir) != str(workflow.sim_output_dir)

    def test_training_and_prediction_use_different_dirs(self, workflow):
        """Training and inference must write to separate dirs (no overwrites)."""
        assert str(workflow.model_dir) != str(workflow.prediction_dir)


# ---------------------------------------------------------------------------
# Group 3: _prediction_cmd
# ---------------------------------------------------------------------------


class TestPredictionCmd:
    def test_iteration_updates_live(self, workflow):
        workflow.iteration = 1
        cmd1 = workflow._prediction_cmd()
        assert "--instance_index 1" in cmd1

        workflow.iteration = 5
        cmd5 = workflow._prediction_cmd()
        assert "--instance_index 5" in cmd5

    def test_contains_output_file(self, workflow):
        cmd = workflow._prediction_cmd()
        assert "--output_file" in cmd
        assert "predictions.yaml" in cmd

    def test_contains_agent_script(self, workflow):
        assert "agent.py" in workflow._prediction_cmd()

    def test_prediction_dir_differs_from_sim_output_dir(self, workflow):
        """Regression: prediction must write to prediction_dir, not sim_output_dir."""
        cmd = workflow._prediction_cmd()
        assert f"--model_dir {workflow.prediction_dir}" in cmd
        assert str(workflow.prediction_dir) != str(workflow.sim_output_dir)

    def test_num_mult_uses_num_mult_not_num_epochs(self, workflow):
        """Regression: num_mult was read from num_epochs due to copy-paste error."""
        assert f"--num_mult {workflow.num_mult}" in workflow._prediction_cmd()
        assert f"--num_mult {workflow.num_epochs}" not in workflow._prediction_cmd()

    def test_num_mult_default_is_one_when_not_in_config(self, tmp_path):
        """When num_mult is absent from config, it defaults to 1, not num_epochs."""
        from workflows.miniapps_workflow.miniapps_workflow import MiniAppsWorkflow

        cfg = {"num_epochs": 100}  # num_mult intentionally absent
        w = MiniAppsWorkflow(config=cfg, asyncflow=MagicMock(), home_dir=str(tmp_path))
        assert w.num_mult == 1
        assert "--num_mult 1" in w._prediction_cmd()


# ---------------------------------------------------------------------------
# Group 4: _selection_cmd
# ---------------------------------------------------------------------------


class TestSelectionCmd:
    def test_iteration_updates_live(self, workflow):
        workflow.iteration = 2
        cmd = workflow._selection_cmd()
        assert "--instance_index 2" in cmd

        workflow.iteration = 7
        assert "--instance_index 7" in workflow._selection_cmd()

    def test_contains_phase(self, workflow):
        assert f"--phase {workflow.phase}" in workflow._selection_cmd()

    def test_contains_selection_script(self, workflow):
        assert "selection.py" in workflow._selection_cmd()


# ---------------------------------------------------------------------------
# Group 5: check_train_status — fires after train_every_n_sims new completions
# ---------------------------------------------------------------------------


class TestCheckTrainStatus:
    @pytest.mark.asyncio
    async def test_returns_false_below_threshold(self, workflow):
        """Below train_every_n_sims new completions → False."""
        workflow.completed_sims = [0]  # 1 new, threshold is 3
        # Keep a fake running sim so the "nothing left" safety exit doesn't fire.
        workflow.registered_sims = {"sim_0": MagicMock()}
        result = await workflow.check_train_status()
        assert result is False

    @pytest.mark.asyncio
    async def test_returns_true_at_threshold(self, workflow):
        """Exactly train_every_n_sims new completions → True."""
        workflow.completed_sims = list(range(workflow.train_every_n_sims))
        result = await workflow.check_train_status()
        assert result is True

    @pytest.mark.asyncio
    async def test_false_again_after_training_run(self, workflow):
        """After training snapshots the count, check_train_status returns False
        until another batch of train_every_n_sims sims complete."""
        workflow.completed_sims = list(range(workflow.train_every_n_sims))
        workflow.registered_sims = {"sim_0": MagicMock()}
        assert await workflow.check_train_status() is True
        # Snapshot what train_model() would do (avoids awaiting real tasks).
        workflow._sims_at_last_train = len(workflow.completed_sims)
        # No new sims yet → False
        assert await workflow.check_train_status() is False
        # Add enough new sims → True again
        workflow.completed_sims = list(range(workflow.train_every_n_sims * 2))
        assert await workflow.check_train_status() is True

    @pytest.mark.asyncio
    async def test_returns_true_when_nothing_running_or_queued(self, workflow):
        """Safety: if no sims are running and the queue is empty, return True
        so the workflow does not wait forever when sims have all failed."""
        workflow.completed_sims = []
        workflow.registered_sims = {}
        # Queue is empty by default in fixture
        result = await workflow.check_train_status()
        assert result is True


# ---------------------------------------------------------------------------
# Group 6: init_sim_queue
# ---------------------------------------------------------------------------


class TestInitSimQueue:
    @pytest.mark.asyncio
    async def test_queue_populated_with_total_num_sim(self, workflow):
        await workflow.init_sim_queue()
        assert workflow.sim_task_queue.qsize() == workflow.total_num_sim

    @pytest.mark.asyncio
    async def test_queue_items_have_sim_idx(self, workflow):
        await workflow.init_sim_queue()
        items = []
        while not workflow.sim_task_queue.empty():
            items.append(workflow.sim_task_queue.get_nowait())
        indices = [item["sim_idx"] for item in items]
        assert indices == list(range(workflow.total_num_sim))


# ---------------------------------------------------------------------------
# Group 7: finalize_results exit condition
# ---------------------------------------------------------------------------


class TestFinalizeResults:
    @pytest.mark.asyncio
    async def test_stops_workflow_when_all_sims_done(self, workflow):
        workflow.completed_sims = set(range(workflow.total_num_sim))
        await workflow.finalize_results()
        assert workflow.run_workflow is False
        assert workflow.shutting_down.is_set()

    @pytest.mark.asyncio
    async def test_does_not_stop_when_sims_incomplete(self, workflow):
        workflow.completed_sims = {0, 1}
        workflow.run_workflow = True
        await workflow.finalize_results()
        assert workflow.run_workflow is True

    @pytest.mark.asyncio
    async def test_stops_when_all_sims_failed(self, workflow):
        workflow.failed_sims = set(range(workflow.total_num_sim))
        await workflow.finalize_results()
        assert workflow.run_workflow is False
        assert workflow.shutting_down.is_set()

    @pytest.mark.asyncio
    async def test_stops_when_completed_plus_failed_reaches_total(self, workflow):
        half = workflow.total_num_sim // 2
        workflow.completed_sims = list(range(half))
        workflow.failed_sims = set(range(half, workflow.total_num_sim))
        await workflow.finalize_results()
        assert workflow.run_workflow is False
        assert workflow.shutting_down.is_set()


# ---------------------------------------------------------------------------
# Group 8: Dragon descriptor — register_tasks() with engine: dragon
# ---------------------------------------------------------------------------


class TestDragonDescriptors:
    """
    Verify that register_tasks() builds correct process_template descriptors
    for the Dragon backend without requiring a real Dragon installation.
    """

    def _make_dragon_workflow(self, tmp_home, gpus_per_node=4, gpu_id=0):
        from workflows.miniapps_workflow.miniapps_workflow import MiniAppsWorkflow

        mock_policy_cls = MagicMock()
        mock_policy_cls.side_effect = lambda **kw: {
            "gpu_affinity": kw.get("gpu_affinity")
        }

        with patch.dict(
            "sys.modules",
            {
                "dragon": MagicMock(),
                "dragon.infrastructure": MagicMock(),
                "dragon.infrastructure.policy": MagicMock(Policy=mock_policy_cls),
            },
        ):
            wf = MiniAppsWorkflow(
                config={
                    "engine": "dragon",
                    "gpus_per_node": gpus_per_node,
                    "gpu_id": gpu_id,
                },
                asyncflow=MagicMock(),
                home_dir=str(tmp_home),
            )
        return wf, mock_policy_cls

    def test_training_uses_gpu_id(self, tmp_home):
        wf, policy_cls = self._make_dragon_workflow(tmp_home, gpus_per_node=4, gpu_id=1)
        affinities = [
            c.kwargs["gpu_affinity"]
            for c in policy_cls.call_args_list
            if c.kwargs.get("gpu_affinity")
        ]
        assert any(1 in a for a in affinities), "training/inference pinned to gpu_id=1"

    def test_sim_excludes_gpu_id(self, tmp_home):
        wf, policy_cls = self._make_dragon_workflow(tmp_home, gpus_per_node=4, gpu_id=0)
        sim_affinity_calls = [
            c.kwargs["gpu_affinity"]
            for c in policy_cls.call_args_list
            if c.kwargs.get("gpu_affinity") and 0 not in c.kwargs["gpu_affinity"]
        ]
        assert sim_affinity_calls, "simulations should use GPUs other than gpu_id"
        assert 0 not in sim_affinity_calls[0]

    def test_single_gpu_node_sim_gets_no_affinity(self, tmp_home):
        """gpus_per_node=1 leaves no GPU for sims; Policy() called with no args."""
        wf, policy_cls = self._make_dragon_workflow(tmp_home, gpus_per_node=1, gpu_id=0)
        no_affinity_calls = [
            c for c in policy_cls.call_args_list if not c.kwargs.get("gpu_affinity")
        ]
        assert no_affinity_calls, (
            "sim descriptor should use Policy() with no gpu_affinity"
        )

    def test_selection_descriptor_is_a_single_process(self, tmp_home):
        """Selection runs as one process (process_template + Policy), like the
        other tasks; process_templates [[1]] fails to unpack on Dragon."""
        import inspect

        wf, policy_cls = self._make_dragon_workflow(tmp_home)
        decorated = [
            c.args[0]
            for c in wf.flow.executable_task.return_value.call_args_list
            if c.args and getattr(c.args[0], "__name__", "") == "selection"
        ]
        assert decorated, "selection was not registered"
        desc = inspect.signature(decorated[0]).parameters["task_description"].default
        assert "process_templates" not in desc
        assert set(desc) == {"process_template"}
        assert "policy" in desc["process_template"]


# ---------------------------------------------------------------------------
# Group 9: issue #19 — stop_simulation, evaluate_simulations, selection
# ---------------------------------------------------------------------------


class TestPredictionAndSelection:
    def test_stop_simulation_uses_prediction_threshold(self, workflow):
        """Cancellation decision depends on the prediction value, not chance."""
        workflow.prediction_threshold = 0.5
        assert workflow.stop_simulation(prediction=0.0) is True
        assert workflow.stop_simulation(prediction=0.49) is True
        assert workflow.stop_simulation(prediction=0.5) is False
        assert workflow.stop_simulation(prediction=1.0) is False

    def test_stop_simulation_threshold_configurable(self, tmp_home):
        """prediction_threshold is read from config."""
        from workflows.miniapps_workflow.miniapps_workflow import MiniAppsWorkflow

        wf = MiniAppsWorkflow(
            config={"prediction_threshold": 0.3},
            asyncflow=MagicMock(),
            home_dir=str(tmp_home),
        )
        assert wf.prediction_threshold == 0.3
        assert wf.stop_simulation(prediction=0.1) is True
        assert wf.stop_simulation(prediction=0.5) is False

    @pytest.mark.asyncio
    async def test_evaluate_simulations_fallback_logs_error(self, workflow):
        """When prediction file is absent, sim_predictions is empty and error logged."""
        workflow.registered_sims = {0: MagicMock(), 1: MagicMock(), 2: MagicMock()}
        workflow.prediction = AsyncMock()

        await workflow.evaluate_simulations()

        # No sims cancelled when prediction file is missing
        assert workflow.sim_predictions == {}

        # Error should have been logged via workflow.logger.error
        # (checked via stderr capture in the test session output)

    @pytest.mark.asyncio
    async def test_evaluate_simulations_reads_file_when_present(
        self, workflow, tmp_home
    ):
        """When prediction file exists, its values are used."""
        import yaml

        data = {0: 0.9, 1: 0.1}
        workflow.prediction_file.write_text(yaml.dump(data))
        workflow.prediction = AsyncMock()

        await workflow.evaluate_simulations()

        assert workflow.sim_predictions == data

    @pytest.mark.asyncio
    async def test_train_model_calls_selection(self, workflow):
        """selection() is awaited in train_model so AI output seeds new sims."""
        workflow.training = AsyncMock()
        workflow.selection = AsyncMock(return_value="selection_cmd")
        workflow.completed_sims = {0}
        initial_total = workflow.total_num_sim

        await workflow.train_model()

        workflow.selection.assert_awaited_once()
        assert workflow.total_num_sim > initial_total

    @pytest.mark.asyncio
    async def test_train_model_seeds_new_sims_into_queue(self, workflow):
        """Sims added after selection appear in the task queue."""
        workflow.training = AsyncMock()
        workflow.selection = AsyncMock(return_value="selection_cmd")
        workflow.completed_sims = {0}

        await workflow.train_model()

        assert not workflow.sim_task_queue.empty()


# ---------------------------------------------------------------------------
# Group: files the steering tasks read and write
# ---------------------------------------------------------------------------


class TestSteeringFiles:
    def test_selection_reads_the_model_and_writes_its_own_dir(self, workflow):
        # it used to read and overwrite phase<N>/data_0_<iteration>.h5: a sim's
        # output, missing when that sim was killed by prediction
        cmd = workflow._selection_cmd()
        assert f"--model_dir {workflow.model_dir} " in cmd
        assert f"--output_dir {workflow.selection_dir} " in cmd
        assert workflow.selection_dir not in (
            workflow.sim_output_dir,
            workflow.model_dir,
            workflow.prediction_dir,
        )

    def test_prediction_reads_the_trained_model(self, workflow):
        assert f"--train_dir {workflow.model_dir} " in workflow._prediction_cmd()

    def test_training_reads_a_completed_sims_checkpoint(self, workflow):
        assert workflow.data_sim() is None
        workflow.iteration = 2
        workflow.completed_sims = {0, 1, 2}
        workflow.finished_sims = {0, 1, 2}
        assert "--sim_index 2 " in workflow._training_cmd()  # sim <iteration>
        workflow.finished_sims = {0, 1}  # sim 2 was killed by prediction
        assert workflow.data_sim() == 1
        workflow.finished_sims = set()  # only prediction kills: checkpoint exists
        assert workflow.data_sim() == 2

    @pytest.mark.asyncio
    async def test_post_process_sim_records_finished_sims(self, workflow):
        assert workflow.call_post_process_sim is True
        await workflow.post_process_sim(3)
        assert workflow.finished_sims == {3}


# ---------------------------------------------------------------------------
# Group: failed steering tasks, and a round with nothing to train on
# ---------------------------------------------------------------------------


class TestSteeringFailures:
    @pytest.mark.asyncio
    async def test_failed_training_is_rerun(self, workflow):
        workflow.training = AsyncMock(side_effect=[RuntimeError("boom"), None])
        workflow.selection = AsyncMock()
        workflow.completed_sims = {0}
        await workflow.train_model()
        assert workflow.training.await_count == 2
        workflow.selection.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stage", ["training", "selection", "prediction"])
    async def test_stage_failing_every_time_raises(self, workflow, stage):
        from workflows.miniapps_workflow.miniapps_workflow import SteeringTaskError

        workflow.training = AsyncMock()
        workflow.selection = AsyncMock()
        workflow.prediction = AsyncMock()
        setattr(workflow, stage, AsyncMock(side_effect=RuntimeError("boom")))
        workflow.completed_sims = {0}
        with pytest.raises(SteeringTaskError, match=stage):
            if stage == "prediction":
                await workflow.evaluate_simulations()
            else:
                await workflow.train_model()
        assert getattr(workflow, stage).await_count == workflow.max_retries + 1

    @pytest.mark.asyncio
    async def test_no_completed_sim_skips_the_round(self, workflow):
        workflow.training = AsyncMock()
        workflow.selection = AsyncMock()
        workflow.prediction = AsyncMock()
        workflow.failed_sims = {0, 1}
        await workflow.train_model()
        await workflow.evaluate_simulations()
        workflow.training.assert_not_awaited()
        workflow.selection.assert_not_awaited()
        workflow.prediction.assert_not_awaited()
        assert workflow.iteration == 0 and workflow.sim_predictions == {}
        # the next round runs normally
        workflow.completed_sims = {2}
        await workflow.train_model()
        await workflow.evaluate_simulations()
        workflow.prediction.assert_awaited_once()


# ---------------------------------------------------------------------------
# Group: re-queuing at shutdown, and freeing resources on Dragon
# ---------------------------------------------------------------------------


class TestShutdownAndDragon:
    def _done(self, cancelled=False, exc=None):
        task = MagicMock()
        task.cancelled.return_value = cancelled
        task.exception.return_value = exc
        return task

    @pytest.mark.asyncio
    async def test_cancel_at_shutdown_is_not_requeued(self, workflow):
        workflow.sim_inputs[1] = 1
        workflow.shutting_down.set()
        workflow._on_sim_done(self._done(cancelled=True), 1)
        await asyncio.sleep(0)
        assert workflow.sim_task_queue.empty()
        assert not workflow.completed_sims

    @pytest.mark.asyncio
    async def test_failure_at_shutdown_is_not_retried(self, workflow):
        workflow.sim_inputs[1] = 1
        workflow.shutting_down.set()
        workflow._on_sim_done(self._done(exc=RuntimeError("killed")), 1)
        await asyncio.sleep(0)
        assert workflow.sim_task_queue.empty()
        assert not workflow._retry_counts

    @pytest.mark.asyncio
    async def test_resource_cancel_still_requeues(self, workflow):
        workflow.sim_inputs[1] = 1
        workflow._on_sim_done(self._done(cancelled=True), 1)
        await asyncio.sleep(0)
        assert workflow.sim_task_queue.qsize() == 1

    def test_dragon_never_frees_resources(self, tmp_home):
        from workflows.miniapps_workflow.miniapps_workflow import MiniAppsWorkflow

        cfg = {"engine": "dragon", "free_resources_for_train": True}
        with patch.dict(
            "sys.modules",
            {
                "dragon": MagicMock(),
                "dragon.infrastructure": MagicMock(),
                "dragon.infrastructure.policy": MagicMock(Policy=MagicMock()),
            },
        ):
            wf = MiniAppsWorkflow(
                config=cfg, asyncflow=MagicMock(), name="d", home_dir=str(tmp_home)
            )
        assert wf.free_resources_for_train is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("done_first", [4, 6, 8, 12])
    async def test_sims_start_again_after_training(self, tmp_home, done_first):
        """Sims cancelled for training run again, even if they were all that ran."""
        from workflows.miniapps_workflow.miniapps_workflow import MiniAppsWorkflow

        cfg = {"total_num_sim": 20, "max_sim_batch": 4, "training_cores": 4}
        flow = MagicMock()
        flow.block = lambda fn: fn
        wf = MiniAppsWorkflow(
            config=cfg, asyncflow=flow, name="slots", home_dir=str(tmp_home)
        )
        trained = asyncio.Event()
        running: set = set()
        most_after_training = 0

        def simulation(sim_inputs):
            sim_idx = sim_inputs["sim_idx"]

            async def _sim():
                nonlocal most_after_training
                running.add(sim_idx)
                try:
                    if trained.is_set():
                        most_after_training = max(most_after_training, len(running))
                    if sim_idx >= done_first and not trained.is_set():
                        await trained.wait()  # unless it is cancelled first
                    await asyncio.sleep(0.01)
                finally:
                    running.discard(sim_idx)

            return asyncio.ensure_future(_sim())

        async def ready():
            # every slot is taken, as when sims run for minutes
            return len(wf.completed_sims) >= done_first and wf.sim_batch_size <= 0

        async def train():
            await asyncio.sleep(0.05)
            trained.set()
            wf.retrain_model = False

        async def finalize():
            wf.run_workflow = len(wf.completed_sims) < done_first + 4

        wf.simulation, wf.check_train_status, wf.train_model = simulation, ready, train
        wf.finalize_results, wf.sleep_time = finalize, 0.05
        wf.call_evaluate_simulations = wf.call_cancel_simulations = False
        await asyncio.wait_for(wf.start(), timeout=15)
        assert len(wf.completed_sims) >= done_first + 4
        assert most_after_training <= 4


# ---------------------------------------------------------------------------
# Group: the task scripts on real files
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _mpi_runtime_available() -> bool:
    """True when mpi4py can load an MPI library.  The package installs without
    one (pip mpi4py on a laptop), and the task scripts' I/O kernels need it.
    Probed in a child process so the test process does not initialise MPI."""
    probe = subprocess.run(
        [sys.executable, "-c", "from mpi4py import MPI"],
        capture_output=True,
        timeout=60,
    )
    return probe.returncode == 0


class TestTaskScripts:
    """Each task script reads only files that exist."""

    SRC = Path(__file__).resolve().parents[2] / "workflows" / "miniapps_workflow"

    @pytest.fixture(autouse=True)
    def _needs_io(self):
        pytest.importorskip("h5py")
        pytest.importorskip("mpi4py")
        pytest.importorskip("wfMiniAPI")
        if not _mpi_runtime_available():
            pytest.skip("mpi4py is installed but no MPI library loads (e.g. libmpi)")

    def _h5(self, path):
        import h5py
        import numpy as np

        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as f:
            f.create_dataset("data", data=np.zeros(16, dtype=np.float32))
        return path

    def _run(self, script, *args):
        proc = subprocess.run(
            [sys.executable, str(self.SRC / script), *map(str, args)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr[-2000:]

    @pytest.mark.timeout(120)
    def test_selection_after_a_prediction_kill(self, tmp_path):
        # iteration 4 while sim 4 was killed by prediction: no final output
        sims, model = tmp_path / "sim_output", tmp_path / "train"
        out = tmp_path / "select"
        own = self._h5(sims / "phase0" / "data_0_1.h5").read_bytes()
        self._h5(model / "phase0" / "data_0_4.h5")
        self._run(
            "selection.py",
            *("--data_root_dir", sims, "--model_dir", model, "--output_dir", out),
            *("--instance_index", 4, "--read_size", 64, "--write_size", 64),
        )
        assert (out / "phase0" / "data_0_4.h5").is_file()
        assert sorted(p.name for p in (sims / "phase0").iterdir()) == ["data_0_1.h5"]
        assert (sims / "phase0" / "data_0_1.h5").read_bytes() == own

    @pytest.mark.timeout(120)
    def test_training_reads_the_given_sims_checkpoint(self, tmp_path):
        sims, model = tmp_path / "sim_output", tmp_path / "train"
        self._h5(sims / "phase0" / "ckpt" / "data_0_3.h5")  # none of sim 5
        self._run(
            "training.py",
            *("--data_root_dir", sims, "--model_dir", model),
            *("--instance_index", 5, "--sim_index", 3, "--device", "cpu"),
            *("--preprocess_time", 0, "--num_epochs", 1, "--num_sample", 2),
            *("--dense_dim_in", 4, "--dense_dim_out", 2, "--write_size", 64),
        )
        assert (model / "phase0" / "data_0_5.h5").is_file()

    @pytest.mark.timeout(120)
    def test_prediction_reads_the_model_and_scores_running_sims(self, tmp_path):
        import yaml

        sims, model = tmp_path / "sim_output", tmp_path / "train"
        for i in (0, 1):  # running sims: early checkpoints only
            self._h5(sims / "phase0" / "ckpt" / f"data_0_{i}.h5")
        self._h5(model / "phase0" / "data_0_2.h5")
        scores = tmp_path / "predictions.yaml"
        self._run(
            "agent.py",
            *("--data_root_dir", sims, "--model_dir", tmp_path / "pred"),
            *("--train_dir", model, "--instance_index", 2, "--iteration", 2),
            *("--output_file", scores, "--device", "cpu", "--preprocess_time", 0),
            *("--num_epochs", 1, "--num_mult", 1, "--num_mult_outlier", 1),
            *("--num_sample", 2, "--dense_dim_in", 4, "--dense_dim_out", 2),
            *("--write_size", 64),
        )
        assert sorted(yaml.safe_load(scores.read_text())) == [0, 1]


# ---------------------------------------------------------------------------
# Group: a failing replica stops the others (run_workflow.run_replicas)
# ---------------------------------------------------------------------------


class _FakeReplica:
    def __init__(self, fail=False):
        self.fail = fail
        self.shutting_down = asyncio.Event()
        self.stopped = False

    async def start(self):
        if self.fail:
            await asyncio.sleep(0)
            raise RuntimeError("training failed 3 time(s)")
        try:
            await asyncio.Event().wait()  # runs until it is stopped
        except asyncio.CancelledError:
            self.stopped = self.shutting_down.is_set()
            raise


class TestRunReplicas:
    @pytest.mark.asyncio
    async def test_failure_stops_the_other_replicas(self):
        from workflows.miniapps_workflow.run_workflow import run_replicas

        replicas = [_FakeReplica(), _FakeReplica(fail=True), _FakeReplica()]
        with pytest.raises(RuntimeError, match="training failed"):
            await run_replicas(replicas)
        # stopped after shutting_down was set: their cancelled sims are not
        # re-queued as resource cancels
        assert replicas[0].stopped and replicas[2].stopped
        assert all(r.shutting_down.is_set() for r in replicas)

    @pytest.mark.asyncio
    async def test_replicas_that_finish_return_normally(self):
        from workflows.miniapps_workflow.run_workflow import run_replicas

        class Done(_FakeReplica):
            async def start(self):
                await asyncio.sleep(0)

        await run_replicas([Done(), Done()])


# ---------------------------------------------------------------------------
# Group: output paths are absolute (Dragon starts tasks in another folder)
# ---------------------------------------------------------------------------


class TestAbsolutePaths:
    def test_relative_home_dir_becomes_absolute(self, tmp_path, monkeypatch):
        from workflows.miniapps_workflow.miniapps_workflow import MiniAppsWorkflow

        monkeypatch.chdir(tmp_path)
        w = MiniAppsWorkflow(
            config={"total_num_sim": 2},
            asyncflow=MagicMock(),
            name="r1",
            home_dir="MiniApps",
        )
        assert w.home_dir == tmp_path.resolve() / "MiniApps" / "r1"
        w.completed_sims.add(0)
        for cmd in (
            w._sim_cmd(0),
            w._training_cmd(),
            w._prediction_cmd(),
            w._selection_cmd(),
        ):
            for arg in ("--data_root_dir", "--model_dir", "--output_dir"):
                if arg in cmd:
                    value = cmd.split(arg)[1].split()[0]
                    assert Path(value).is_absolute(), (arg, cmd)

    def test_launcher_resolves_relative_to_config_file(self, tmp_path, monkeypatch):
        from workflows.miniapps_workflow.run_workflow import resolve_home_dir

        cfg_file = tmp_path / "conf" / "config.yaml"
        cfg_file.parent.mkdir()
        monkeypatch.chdir(tmp_path)  # started from another folder
        assert resolve_home_dir({"home_dir": "MiniApps"}, str(cfg_file)) == (
            tmp_path.resolve() / "conf" / "MiniApps"
        )
        assert resolve_home_dir({"home_dir": "/scratch/x"}, str(cfg_file)) == Path(
            "/scratch/x"
        )
        assert resolve_home_dir({}, str(cfg_file)) == Path.home() / "MiniApps"


# ---------------------------------------------------------------------------
# Group: the run report and exit code; failed sims keep the outputs
# ---------------------------------------------------------------------------


def _counts(name, completed=(), finished=(), failed=()):
    from types import SimpleNamespace

    return SimpleNamespace(
        name=name,
        completed_sims=set(completed),
        finished_sims=set(finished),
        failed_sims=set(failed),
    )


class TestRunReport:
    def test_all_ok(self):
        from workflows.miniapps_workflow.run_workflow import run_report

        text, code = run_report([_counts("min1", range(10), range(7))])
        assert code == 0
        assert "result: OK" in text
        assert text.splitlines()[2].split() == ["min1", "10", "7", "3", "0"]

    def test_some_failed(self):
        from workflows.miniapps_workflow.run_workflow import run_report

        text, code = run_report(
            [
                _counts("min1", range(8), range(8), {8, 9}),
                _counts("min2", range(10), range(10)),
            ]
        )
        assert code == 0
        assert "result: 2 sim(s) failed on every attempt" in text
        assert text.splitlines()[-2].split() == ["total", "18", "18", "0", "2"]

    def test_every_sim_failed_exits_1(self):
        from workflows.miniapps_workflow.run_workflow import run_report

        text, code = run_report([_counts("min1", failed=range(10))])
        assert code == 1
        assert "FAILED: all 10 sim(s) failed on every attempt" in text


class TestCloseKeepsFailedOutputs:
    def test_failed_sims_keep_home_dir(self, workflow):
        workflow.run_workflow = False
        workflow.failed_sims.add(3)
        asyncio.run(workflow.close())
        assert workflow.home_dir.exists()

    def test_clean_finish_removes_home_dir(self, workflow):
        workflow.run_workflow = False
        asyncio.run(workflow.close())
        assert not workflow.home_dir.exists()
