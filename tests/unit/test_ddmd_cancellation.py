"""DDMD's optional early cancellation: stop_simulation() and check_train_status().

The workflow is built without __init__ (which needs the DeepDriveMD
experiment config); only the attributes these two methods read are set.
"""

import asyncio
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
