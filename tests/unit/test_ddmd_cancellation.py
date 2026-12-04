"""DDMD's optional early cancellation: stop_simulation() and check_train_status().

The workflow is built without __init__ (which needs the DeepDriveMD
experiment config); only the attributes these two methods read are set.
"""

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
    async def test_threshold_grows_with_each_stage(self):
        wf = make(num_sims=4, stage_idx=1)
        wf.completed_sims = set(range(4))
        assert await wf.check_train_status() is False
        wf.completed_sims = set(range(8))
        assert await wf.check_train_status() is True
