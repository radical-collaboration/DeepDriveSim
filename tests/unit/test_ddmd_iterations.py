"""DDMD's second iteration: restart frames that exist, MD data only from runs that
wrote it, and a clear error when no sim of an iteration completed."""

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("radical.asyncflow", reason="radical.asyncflow not installed")
h5py = pytest.importorskip("h5py", reason="h5py not installed")
np = pytest.importorskip("numpy", reason="numpy not installed")


def _md_run(task_dir, n_frames=10, complete=True):
    """A molecular_dynamics_runs task directory as run_openmm.py leaves it."""
    task_dir.mkdir(parents=True)
    if not complete:  # a sim that failed: its config, no outputs
        (task_dir / "stage_task.yaml").write_text("x: 1\n")
        return
    with h5py.File(task_dir / "run.h5", "w") as f:
        f["contact_map"] = np.zeros((n_frames, 4))
        f["rmsd"] = np.zeros(n_frames)
    (task_dir / "run.dcd").write_text("")
    (task_dir / "run.pdb").write_text("")


class TestLastNMdRuns:
    def test_skips_runs_without_outputs(self, tmp_path):
        from workflows.ddmd_workflow.data.api import DeepDriveMD_API

        md = tmp_path / "molecular_dynamics_runs"
        _md_run(md / "stage0000" / "task0000")
        _md_run(md / "stage0000" / "task0001")
        _md_run(md / "stage0001" / "task0000", complete=False)
        _md_run(md / "stage0001" / "task0001")

        runs = DeepDriveMD_API(tmp_path).get_last_n_md_runs()
        assert [p.split("/")[-2:] for p in runs["data_files"]] == [
            ["task0000", "run.h5"],
            ["task0001", "run.h5"],
            ["task0001", "run.h5"],
        ]
        assert "stage0001/task0000" not in " ".join(runs["traj_files"])
        assert len(runs["traj_files"]) == len(runs["structure_files"]) == 3


class TestAgentFrames:
    def test_outlier_maps_to_the_right_run_and_frame(self, tmp_path):
        """10 frames per run while the config says 100: index 13 is run 1,
        frame 3 (it was run 0, frame 13, past the end of its trajectory)."""
        import workflows.ddmd_workflow.agents.lof.lof as lof

        files = []
        for i in range(3):
            d = tmp_path / f"task{i:04d}"
            _md_run(d, n_frames=10)
            files.append(str(d / "run.h5"))
        md_data = {
            "data_files": files,
            "traj_files": [f.replace(".h5", ".dcd") for f in files],
            "structure_files": [f.replace(".h5", ".pdb") for f in files],
        }
        lof.cfg = SimpleNamespace(n_traj_frames=100)
        outliers = lof.generate_outliers(
            md_data, files, np.array([13, 29, 0]), np.zeros(3), np.zeros(3)
        )
        got = [(o["traj_file"].split("/")[-2], o["frame"]) for o in outliers]
        assert got == [("task0001", 3), ("task0002", 9), ("task0000", 0)]


class TestNoCompletedSim:
    def test_training_refuses_with_a_clear_error(self):
        from workflows.ddmd_workflow.ddmd_workflow import (
            DDMdWorkflow,
            StageFailedError,
        )

        wf = DDMdWorkflow.__new__(DDMdWorkflow)
        wf.name, wf.stage_idx, wf.iteration = "ddmd1", 1, 1
        wf.completed_sims, wf.failed_sims = set(), {0, 1, 2, 3}
        with pytest.raises(StageFailedError, match="no simulation of iteration 2"):
            asyncio.run(wf.train_model())
        assert wf.iteration == 1  # not counted as a training iteration


class TestRestartPdb:
    def test_restart_pdb_is_complete_when_write_pdb_returns(self, tmp_path):
        """The next sim reads the restart PDB at once: it must hold every atom
        (an unclosed MDAnalysis writer left 406 of 504 on disk)."""
        mda = pytest.importorskip("MDAnalysis", reason="MDAnalysis not installed")
        from pathlib import Path

        from workflows.ddmd_workflow.data.api import DeepDriveMD_API

        src = (
            Path(__file__).parents[2]
            / "workflows/ddmd_workflow/data/bba/system/1FME-unfolded.pdb"
        )
        uni = mda.Universe(str(src))
        dcd = tmp_path / "run.dcd"
        with mda.Writer(str(dcd), uni.atoms.n_atoms) as w:
            for _ in range(3):
                w.write(uni.atoms)
        out = tmp_path / "restart.pdb"
        DeepDriveMD_API.write_pdb(out, src, dcd, 1)
        n_atoms = sum(1 for line in open(out) if line.startswith("ATOM"))
        assert n_atoms == uni.atoms.n_atoms
