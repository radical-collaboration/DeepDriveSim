"""DDMD's steering: training trigger, iterations, re-queues and stage failures.

The workflow is built without __init__ (which needs the DeepDriveMD
experiment config); only the attributes the methods under test read are set.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("radical.asyncflow", reason="radical.asyncflow not installed")

from workflows.ddmd_workflow.ddmd_workflow import DDMdWorkflow  # noqa: E402


def make(num_sims=4, fraction=1.0, threshold=0.5, stage_idx=0):
    wf = DDMdWorkflow.__new__(DDMdWorkflow)
    wf.num_sims = num_sims
    wf._train_after_fraction = fraction
    wf.prediction_threshold = threshold
    wf.stage_idx = stage_idx
    wf.completed_sims = set()
    wf.failed_sims = set()
    return wf


class TestStopSimulation:
    def test_cancels_below_threshold_only(self):
        wf = make(threshold=0.5)
        assert wf.stop_simulation(prediction=0.1) is True
        assert wf.stop_simulation(prediction=0.5) is False
        assert wf.stop_simulation(prediction=0.9) is False

    def test_unscored_sim_is_not_cancelled(self):
        """No prediction means the agent has not scored it yet, not that it is bad."""
        assert make().stop_simulation() is False


class TestCheckTrainStatus:
    @pytest.mark.asyncio
    async def test_default_waits_for_all_sims(self):
        wf = make(num_sims=4)
        wf.completed_sims = {0, 1, 2}
        assert await wf.check_train_status() is False
        wf.completed_sims.add(3)
        assert await wf.check_train_status() is True

    @pytest.mark.asyncio
    async def test_fraction_trains_while_sims_still_run(self):
        wf = make(num_sims=4, fraction=0.5)
        wf.completed_sims = {0}
        assert await wf.check_train_status() is False
        wf.completed_sims.add(1)
        assert await wf.check_train_status() is True

    @pytest.mark.asyncio
    async def test_failed_sims_count_toward_the_threshold(self):
        wf = make(num_sims=4)
        wf.completed_sims = {0, 1}
        wf.failed_sims = {2, 3}
        assert await wf.check_train_status() is True

    @pytest.mark.asyncio
    async def test_each_iteration_trains_again(self):
        """Iteration 2 re-runs sims 0-3 (the same indices): it must train again.

        It used to need num_sims * (stage_idx + 1) completed sims, but a set of
        the indices 0-3 never grows past 4, so the second iteration waited forever.
        """
        wf = make(num_sims=4)
        wf.experiment_config = SimpleNamespace(max_iteration=3)
        wf.sim_task_queue = asyncio.Queue()
        wf.shutting_down = asyncio.Event()
        wf.run_workflow = True
        wf.sim_inputs = {}
        wf._retry_counts = {2: 1}
        wf._on_ready = None
        wf.logger = MagicMock()
        wf.name = "ddmd1"

        for iteration in (1, 2):
            wf.completed_sims.update(range(4))  # the same sims 0-3 each time
            assert await wf.check_train_status() is True, iteration
            await wf.finalize_results()
            assert wf.stage_idx == iteration
            # the next iteration starts from zero, with sims 0-3 queued again
            assert not wf.completed_sims and not wf.failed_sims
            assert not wf._retry_counts
            assert await wf.check_train_status() is False
            assert wf.sim_task_queue.qsize() == 4 * iteration
        assert wf.run_workflow is True

        wf.completed_sims.update(range(4))
        assert await wf.check_train_status() is True
        await wf.finalize_results()  # max_iteration reached
        assert wf.run_workflow is False


# ---------------------------------------------------------------------------
# enable_cancellation is refused (no per-sim score to cancel on yet)
# ---------------------------------------------------------------------------


class TestCancellationUnsupported:
    def test_enabled_is_refused(self):
        from workflows.ddmd_workflow.ddmd_workflow import _check_cancellation_supported

        with pytest.raises(ValueError, match="not supported yet"):
            _check_cancellation_supported({"enable_cancellation": True})

    def test_disabled_or_absent_is_fine(self):
        from workflows.ddmd_workflow.ddmd_workflow import _check_cancellation_supported

        _check_cancellation_supported({"enable_cancellation": False})
        _check_cancellation_supported({})


def make_running(num_sims=4, fraction=1.0):
    """A workflow with what finalize_results and add_sims_to_queue use."""
    wf = make(num_sims=num_sims, fraction=fraction)
    wf.experiment_config = SimpleNamespace(max_iteration=3)
    wf.sim_task_queue = asyncio.Queue()
    wf.shutting_down = asyncio.Event()
    wf.run_workflow = True
    wf.sim_inputs = {i: f"sys{i}.pdb" for i in range(num_sims)}
    wf._retry_counts = {}
    wf._on_ready = None
    wf.logger = MagicMock()
    wf.name = "ddmd1"
    wf.max_retries = 2
    return wf


# ---------------------------------------------------------------------------
# A failed sim is re-queued (add_sims_to_queue used to do nothing)
# ---------------------------------------------------------------------------


class TestRequeue:
    @pytest.mark.asyncio
    async def test_failed_sim_is_queued_again_with_its_input(self):
        wf = make_running()
        await wf.add_sims_to_queue([2])
        assert wf.sim_task_queue.get_nowait() == {"sim_idx": 2}
        assert wf.sim_inputs[2] == "sys2.pdb"

    @pytest.mark.asyncio
    async def test_unknown_sim_is_refused(self):
        wf = make_running()
        with pytest.raises(ValueError):
            await wf.add_sims_to_queue([9])


# ---------------------------------------------------------------------------
# train_after_fraction < 1: the next iteration waits for the running sims
# ---------------------------------------------------------------------------


class TestPartialTraining:
    @pytest.mark.asyncio
    async def test_next_iteration_waits_for_running_sims(self):
        wf = make_running(num_sims=4, fraction=0.5)
        wf.completed_sims = {0, 1}  # training started at half; sims 2, 3 still run
        assert await wf.check_train_status() is True

        finalize = asyncio.create_task(wf.finalize_results())
        await asyncio.sleep(0.05)
        assert not finalize.done()
        assert wf.sim_task_queue.empty()  # sims 2 and 3 are not queued twice

        wf.completed_sims.add(2)
        wf.failed_sims.add(3)
        await asyncio.wait_for(finalize, timeout=5)
        assert wf.sim_task_queue.qsize() == 4
        assert not wf.completed_sims and not wf.failed_sims


# ---------------------------------------------------------------------------
# Training and agent failures: re-run, then stop (they used to be only logged)
# ---------------------------------------------------------------------------


class TestStageFailures:
    @pytest.mark.asyncio
    async def test_success_runs_once(self, tmp_path):
        wf = make_running()
        count = tmp_path / "count"
        await wf._run_stage("training", f"echo x >> {count}")
        assert count.read_text().count("x") == 1

    @pytest.mark.asyncio
    async def test_failure_is_rerun_then_raises(self, tmp_path):
        from workflows.ddmd_workflow.ddmd_workflow import StageFailedError

        wf = make_running()
        count = tmp_path / "count"
        with pytest.raises(StageFailedError, match="training failed 3 time"):
            await wf._run_stage("training", f"echo x >> {count}; exit 3")
        assert count.read_text().count("x") == 3

    @pytest.mark.asyncio
    async def test_failure_then_success_carries_on(self, tmp_path):
        wf = make_running()
        flag = tmp_path / "failed_once"
        await wf._run_stage("agent", f"test -e {flag} || {{ touch {flag}; exit 1; }}")
        assert flag.exists()


def test_wrapper_defaults_exist():
    """The default wrappers named in __init__ are files in the workflow dir."""
    import workflows.ddmd_workflow.ddmd_workflow as mod

    here = Path(mod.__file__).parent
    source = Path(mod.__file__).read_text()
    for name in ("delta_tf_gpu_wrapper.sh", "delta_tf_cpu_wrapper.sh"):
        assert f'"{name}"' in source
        assert (here / name).is_file()


@pytest.mark.parametrize("name", ["delta_tf_gpu_wrapper.sh", "delta_tf_cpu_wrapper.sh"])
@pytest.mark.parametrize("pyver", ["python3.11", "python3.13"])
def test_wrapper_finds_nvidia_libs_for_any_python(tmp_path, name, pyver):
    """The wrappers put the venv's bundled nvidia libs on LD_LIBRARY_PATH whatever
    the venv's Python version (they hard-coded python3.11)."""
    import subprocess

    import workflows.ddmd_workflow.ddmd_workflow as mod

    wrapper = Path(mod.__file__).parent / name
    venv = tmp_path / "ve"
    nvidia = venv / "lib" / pyver / "site-packages" / "nvidia"
    (nvidia / "cudnn" / "lib").mkdir(parents=True)
    (venv / "bin").mkdir()
    python = venv / "bin" / "python"
    python.write_text('#!/bin/sh\necho "$LD_LIBRARY_PATH"\n')
    python.chmod(0o755)
    out = subprocess.run(
        ["bash", str(wrapper), str(python)], capture_output=True, text=True, check=True
    )
    assert f"{nvidia}/cudnn/lib" in out.stdout
    assert "WARNING" not in out.stderr
