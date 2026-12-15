"""Dummy workflow: the campaign ends after pruning, training fits a model, and a
sim with no output to score is not scored 0 (which got it cancelled)."""

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

pytest.importorskip("radical.asyncflow", reason="radical.asyncflow not installed")

from workflows.dummy_workflow.dummy_workflow import DummyWorkflow  # noqa: E402

SRC = Path(__file__).resolve().parents[2] / "workflows" / "dummy_workflow"


def _load(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"dummy_{name}", SRC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def workflow(tmp_path):
    return DummyWorkflow(
        config={"num_inputs": 3}, asyncflow=MagicMock(), name="t", home_dir=tmp_path
    )


class TestPruning:
    @pytest.mark.asyncio
    async def test_pruned_sim_counts_as_done_and_the_campaign_ends(self, workflow):
        # config_2 was cancelled for resources: it has a score and is queued again
        workflow.sim_inputs = {"config_0": 0, "config_1": 1, "config_2": 2}
        workflow.completed_sims = {"config_0", "config_1"}
        await workflow.sim_task_queue.put({"sim_idx": "config_2"})
        workflow.sim_predictions = {"config_2": 0.1}

        await workflow.finalize_results()

        assert "config_2" in workflow.completed_sims
        assert workflow.run_workflow is False  # it used to stay True forever

    @pytest.mark.asyncio
    async def test_unscored_and_high_scoring_sims_stay_queued(self, workflow):
        workflow.sim_inputs = {"config_0": 0, "config_1": 1, "config_2": 2}
        await workflow.sim_task_queue.put({"sim_idx": "config_1"})
        await workflow.sim_task_queue.put({"sim_idx": "config_2"})
        workflow.sim_predictions = {"config_1": 0.9}  # config_2 unscored

        await workflow.finalize_results()

        queued = []
        while not workflow.sim_task_queue.empty():
            queued.append(workflow.sim_task_queue.get_nowait())
        assert {"sim_idx": "config_1"} in queued and {"sim_idx": "config_2"} in queued
        assert workflow.run_workflow is True


def _sim_output(directory, n_files=2):
    directory.mkdir(parents=True)
    for i in range(n_files):
        x = np.random.rand(20, 1)
        np.savez(directory / f"out_{i}.npz", x=x, y=2 * x)


class TestTraining:
    def test_training_fits_and_saves_a_model(self, tmp_path):
        pytest.importorskip("sklearn")
        train = _load("train")
        _sim_output(tmp_path / "sim_output" / "config_0")
        model_file = tmp_path / "model.pkl"
        asyncio.run(
            train.train(
                str(model_file),
                str(tmp_path / "sim_output"),
                str(tmp_path / "train"),
                str(tmp_path / "val"),
            )
        )
        assert model_file.is_file()  # never written before: no file was loaded

    def test_sim_dir_check_counts_sims_with_output(self, tmp_path):
        train = _load("train")
        (tmp_path / "config_0").mkdir()  # a sim that has written nothing yet
        assert asyncio.run(train.check_sim_dir(tmp_path)) is False
        _sim_output(tmp_path / "config_1", n_files=1)
        assert asyncio.run(train.check_sim_dir(tmp_path)) is True


class TestPrediction:
    def test_sim_without_output_is_not_scored(self, tmp_path):
        predict = _load("predict")
        sims = tmp_path / "sim_output"
        _sim_output(sims / "config_0")
        (sims / "config_1").mkdir()
        (sims / "config_1" / "partial.tmp").write_text("")  # files moved to train/
        out = tmp_path / "predictions.yml"
        asyncio.run(predict.predict("model.pkl", str(sims), str(out)))

        import yaml

        scores = yaml.safe_load(out.read_text())
        assert list(scores) == ["config_0"]  # config_1 used to get 0, i.e. cancelled


def test_kill_all_is_gone():
    assert not (SRC / "kill_all.py").exists()
    assert not (SRC / "slurm.yaml").exists()
