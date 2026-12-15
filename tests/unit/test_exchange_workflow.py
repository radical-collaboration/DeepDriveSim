"""Exchange workflow: signals, state reading, failure handling and config.

The workflow modules import OpenMM; these tests skip without it.  End-to-end
runs need GROMACS force fields as well and are not part of the unit tests.
"""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

pytest.importorskip("openmm", reason="OpenMM not installed")
pytest.importorskip("radical.asyncflow", reason="radical.asyncflow not installed")

SRC = Path(__file__).resolve().parents[2] / "workflows" / "exchange_workflow"
sys.path.insert(0, str(SRC))  # the workflow imports its modules top-level

import exchange  # noqa: E402
import md_common  # noqa: E402
from replica_signals import ReplicaSignalSet, RunStoppedError  # noqa: E402

from workflows.exchange_workflow.exchange_workflow import ExchangeWorkflow  # noqa: E402
from workflows.exchange_workflow.run_workflow import _resolve_paths  # noqa: E402


def make_workflow(tmp_path, n=3, **cfg):
    config = {
        "input": str(SRC / "input"),
        "work_dir": str(tmp_path / "out"),
        "gro_files": [f"md_temp_{i + 1}.gro" for i in range(n)],
        "temperatures": [300 + 10 * i for i in range(n)],
        **cfg,
    }
    return ExchangeWorkflow(config=config, asyncflow=MagicMock())


class TestSignals:
    def test_stale_signals_are_cleared_at_start(self, tmp_path):
        (tmp_path / "ready_0000_0000.signal").touch()
        (tmp_path / "stop.signal").touch()
        (tmp_path / "keep.txt").touch()
        signals = ReplicaSignalSet(tmp_path, 1)
        assert not signals.ready[0].is_set(0)
        assert not signals.ready[0].stopped()
        assert (tmp_path / "keep.txt").exists()

    def test_wait_gives_up_when_the_run_stops(self, tmp_path):
        signals = ReplicaSignalSet(tmp_path, 1)

        async def go():
            waiting = asyncio.create_task(signals.resume[0].wait(0, poll_interval=0.01))
            await asyncio.sleep(0.05)
            signals.stop()
            with pytest.raises(RunStoppedError):
                await asyncio.wait_for(waiting, timeout=2)

        asyncio.run(go())


class TestStateRecords:
    def _write(self, work_dir, rid, records):
        path = work_dir / f"state_{rid:04d}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records))

    def test_each_replica_reads_its_own_record(self, tmp_path):
        self._write(tmp_path, 0, [{"potential_energy": -1.0, "target_temp": 300}])
        (tmp_path / "state_0001.jsonl").write_text("")  # replica 1 wrote nothing
        with pytest.raises(ValueError, match="replica 1"):
            exchange._load_replica_states([0, 1], 0, tmp_path)

    def test_empty_first_file_is_a_clear_error(self, tmp_path):
        (tmp_path / "state_0000.jsonl").write_text("")
        with pytest.raises(ValueError, match="Empty state file"):
            exchange._load_replica_states([0], 0, tmp_path)

    def test_last_record_wins(self, tmp_path):
        self._write(
            tmp_path,
            0,
            [
                {"potential_energy": -1.0, "target_temp": 300},
                {"potential_energy": -2.0, "target_temp": 300},
            ],
        )
        poten, temp = exchange._load_replica_states([0], 1, tmp_path)
        assert poten == {0: -2.0} and temp == {0: 300}


class TestFailures:
    def test_replicas_are_not_rerun(self, tmp_path):
        assert make_workflow(tmp_path).max_retries == 0

    def test_failed_replica_stops_the_run(self, tmp_path):
        wf = make_workflow(tmp_path)
        wf.failed_sims.add("MD_2")
        with pytest.raises(RuntimeError, match="MD_2"):
            wf._raise_if_stuck()

    def test_failed_exchange_loop_stops_the_run(self, tmp_path):
        wf = make_workflow(tmp_path)

        async def go():
            async def boom():
                raise OSError("checkpoint unreadable")

            wf._exchange_task = asyncio.create_task(boom())
            await asyncio.sleep(0)
            with pytest.raises(RuntimeError, match="exchange loop failed"):
                wf._raise_if_stuck()

        asyncio.run(go())

    def test_running_is_not_stuck(self, tmp_path):
        make_workflow(tmp_path)._raise_if_stuck()  # no exchange task, no failures

    def test_requeue_keeps_the_index(self, tmp_path):
        wf = make_workflow(tmp_path)

        async def go():
            await wf.init_sim_queue()
            while not wf.sim_task_queue.empty():
                wf.sim_task_queue.get_nowait()
            await wf.add_sims_to_queue(["MD_1"])
            return wf.sim_task_queue.get_nowait()

        assert asyncio.run(go()) == {"sim_idx": "MD_1", "rid": 1}


class TestConfig:
    def test_platform_and_force_fields_come_from_the_config(self, tmp_path):
        wf = make_workflow(tmp_path, platform="CPU", gromacs_top_dir="/ff/top")
        assert wf.platform == "CPU" and wf.top_include_dir == "/ff/top"

    def test_defaults(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GMXDATA", "/opt/gromacs/share/gromacs")
        wf = make_workflow(tmp_path)
        assert wf.platform is None  # OpenMM picks the fastest platform
        assert wf.top_include_dir == "/opt/gromacs/share/gromacs/top"

    def test_debug_is_read(self, tmp_path):
        assert make_workflow(tmp_path, debug=True).debug is True

    def test_mixed_precision_only_on_gpu_platforms(self, monkeypatch):
        monkeypatch.delenv("OPENMM_DEFAULT_PLATFORM", raising=False)
        platform, props = md_common.platform_and_properties("CPU")
        assert platform.getName() == "CPU" and props == {}
        assert md_common.platform_and_properties(None) == (None, {})

    def test_environment_names_the_platform_when_the_config_does_not(self, monkeypatch):
        monkeypatch.setenv("OPENMM_DEFAULT_PLATFORM", "Reference")
        platform, _ = md_common.platform_and_properties(None)
        assert platform.getName() == "Reference"
        platform, _ = md_common.platform_and_properties("CPU")  # the config wins
        assert platform.getName() == "CPU"

    def test_shipped_config_leaves_the_platform_to_the_node(self):
        import yaml

        cfg = yaml.safe_load((SRC / "config.yaml").read_text())
        assert cfg["platform"] is None
        sbatch = (SRC / "delta_gpu_sbatch.sh").read_text()
        assert 'OPENMM_DEFAULT_PLATFORM="${OPENMM_DEFAULT_PLATFORM:-OpenCL}"' in sbatch

    def test_relative_paths_are_relative_to_the_config_file(self, tmp_path):
        config_file = tmp_path / "conf" / "config.yaml"
        cfg = _resolve_paths(
            {"input": "input", "work_dir": "/abs/out", "top_file": "x.top"},
            str(config_file),
        )
        assert cfg["input"] == str(tmp_path / "conf" / "input")
        assert cfg["work_dir"] == "/abs/out"
        assert cfg["top_file"] == "x.top"  # a file name inside input, unchanged

    def test_shipped_config_has_no_absolute_user_paths(self):
        import yaml

        cfg = yaml.safe_load((SRC / "config.yaml").read_text())
        for key in ("input", "work_dir"):
            assert not Path(cfg[key]).is_absolute(), key
