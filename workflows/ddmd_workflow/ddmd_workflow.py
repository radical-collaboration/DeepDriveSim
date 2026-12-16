import asyncio
import itertools
import os
import shutil
from pathlib import Path

import yaml

from ddsim.ddsim_manager import DDSimManager
from workflows.ddmd_workflow.config import ExperimentConfig
from workflows.ddmd_workflow.data.api import DeepDriveMD_API


def _load_camp_config(config_file) -> dict:
    path = Path(config_file)
    if path.exists():
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        return {
            k: os.path.expandvars(v) if isinstance(v, str) else v
            for k, v in raw.items()
        }
    return {}


def _check_cancellation_supported(camp_cfg: dict) -> None:
    """Refuse enable_cancellation: there is no per-sim score to cancel on yet.

    The LOF agent writes outlier frames (trajectory, frame, LOF score) that seed
    the next iteration; it does not score each running sim, so cancel_sims()
    would never cancel anything and a run with the option on would only appear
    to use it.
    """
    if camp_cfg.get("enable_cancellation", False):
        raise ValueError(
            "enable_cancellation is not supported yet for the DDMD workflow: the "
            "LOF agent produces outlier frames, not a score per simulation. "
            "Set enable_cancellation: false."
        )


class StageFailedError(RuntimeError):
    """A training or agent stage failed on every attempt."""


class DDMdWorkflow(DDSimManager):
    """DeepDriveMD workflow: orchestrates MD simulations, ML training,
    aggregation, model selection, and agent-based inference stages.

    Extends DDSimManager to implement the full DeepDriveMD adaptive loop
    using asyncflow for task scheduling and execution.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(name=kwargs.get("name", "ddsim"))

        # Callback injected by the campaign wrapper to signal downstream workflows.
        # Called once per completed iteration — the CM decides how many dependent
        # replicas to queue per signal.
        self._on_ready = kwargs.get("on_ready", None)

        self.flow = kwargs.get("asyncflow", None)
        if self.flow is None:
            raise ValueError("Unable to initiate DDMdWorkflow w/o asyncflow")

        # Load campaign config and extract workflow parameters.
        camp_cfg = (
            _load_camp_config(kwargs["camp_config"]) if "camp_config" in kwargs else {}
        )
        _check_cancellation_supported(camp_cfg)
        _here = Path(__file__).parent
        config = camp_cfg.get("ddsim_config") or kwargs.get("config")
        self.debug = camp_cfg.get("debug", kwargs.get("debug", False))
        self.tf_gpu_wrapper = (
            camp_cfg.get("tf_gpu_wrapper")
            or kwargs.get("tf_gpu_wrapper")
            or str(_here / "delta_tf_gpu_wrapper.sh")
        )
        self.tf_cpu_wrapper = (
            camp_cfg.get("tf_cpu_wrapper")
            or kwargs.get("tf_cpu_wrapper")
            or str(_here / "delta_tf_cpu_wrapper.sh")
        )

        # Load experiment config, making experiment_directory and node_local_path
        # unique per replica to avoid data collisions when running multiple replicas.
        with open(config) as _fp:
            _raw = yaml.safe_load(_fp)
        for _k, _v in _raw.items():
            if isinstance(_v, str):
                _raw[_k] = os.path.expandvars(_v)
        _exp_dir = Path(_raw["experiment_directory"])
        _replica_name = kwargs.get("name", "ddsim")
        _raw["experiment_directory"] = str(
            _exp_dir.parent / f"{_exp_dir.name}-{_replica_name}"
        )
        if _raw.get("node_local_path"):
            _raw["node_local_path"] = str(Path(_raw["node_local_path"]) / _replica_name)
        self.experiment_config = ExperimentConfig(**_raw)

        agg_stage = self.experiment_config.aggregation_stage
        self.skip_aggregation = agg_stage.skip_aggregation
        self.api = DeepDriveMD_API(self.experiment_config.experiment_directory)

        self.workflow_id = "ddsim_workflow"
        self.stage_idx = 0

        self._init_experiment_dir()
        self.stage_config = self._generate_stage_config()

        # Copy the config YAML into the experiment directory for reproducibility.
        shutil.copy(config, self.experiment_config.experiment_directory)

        self.num_sims = self.experiment_config.molecular_dynamics_stage.num_tasks
        self.max_sim_batch = self.num_sims
        self.sim_batch_size = self.max_sim_batch
        self.max_retries = 2  # re-queue failed sims up to this many times

        self.free_resources_for_train = False
        self.call_cancel_simulations = False  # see _check_cancellation_supported
        self.call_finalize_results = True
        self.call_evaluate_simulations = True

        self.training_cores = 1
        self.iteration = 0
        self.retrain_model = True
        self.prediction_threshold = float(camp_cfg.get("prediction_threshold", 0.5))
        # Trigger training after this fraction of sims complete (not all); the
        # iteration still ends only once every sim has completed or failed.
        self._train_after_fraction = float(camp_cfg.get("train_after_fraction", 1.0))

        self.register_tasks()
        self.sim_inputs = {}
        self.train_models = []

    # --------------------------------------------------------------------------
    async def _signal_ready(self) -> None:
        """Signal the CM that this workflow has produced enough data."""
        if self._on_ready is not None:
            result = self._on_ready()
            if asyncio.iscoroutine(result):
                await result

    # --------------------------------------------------------------------------
    def _generate_stage_config(self):
        """Initialise each stage's task_config with shared experiment settings."""
        stage_config = {}

        cfg = self.experiment_config.molecular_dynamics_stage
        self._init_update_config(cfg)
        stage_config["molecular_dynamics_stage"] = cfg

        cfg = self.experiment_config.machine_learning_stage
        self._init_update_config(cfg)
        stage_config["machine_learning_stage"] = cfg

        cfg = self.experiment_config.aggregation_stage
        self._init_update_config(cfg)
        stage_config["aggregation_stage"] = cfg

        cfg = self.experiment_config.agent_stage
        self._init_update_config(cfg)
        stage_config["agent_stage"] = cfg

        cfg = self.experiment_config.model_selection_stage
        self._init_update_config(cfg)
        stage_config["model_selection_stage"] = cfg

        return stage_config

    # --------------------------------------------------------------------------
    def _init_experiment_dir(self) -> None:
        """Create the experiment directory tree for all workflow stages."""
        self.experiment_config.experiment_directory.mkdir(parents=True, exist_ok=True)
        self.api.molecular_dynamics_stage.runs_dir.mkdir(parents=True, exist_ok=True)
        self.api.aggregation_stage.runs_dir.mkdir(parents=True, exist_ok=True)
        self.api.machine_learning_stage.runs_dir.mkdir(parents=True, exist_ok=True)
        self.api.model_selection_stage.runs_dir.mkdir(parents=True, exist_ok=True)
        self.api.agent_stage.runs_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------------------------
    async def init_sim_queue(self):
        """Populate the simulation task queue with initial PDB inputs.

        Cycles through available PDB files in round-robin order so tasks
        are spread evenly across the available input structures.
        """
        cfg = self.experiment_config.molecular_dynamics_stage
        initial_pdbs = self.api.get_initial_pdbs(cfg.task_config.initial_pdb_dir)
        if not initial_pdbs:
            raise FileNotFoundError(
                f"No PDB files found in '{cfg.task_config.initial_pdb_dir}'. "
                f"Expected PDB files matching pattern '*/*.pdb' "
                f"(files must be inside subdirectories)."
            )
        filenames = itertools.cycle(initial_pdbs)
        for sim_idx in range(self.num_sims):
            next_file = next(filenames)
            await self.sim_task_queue.put({"sim_idx": sim_idx})
            self.sim_inputs[sim_idx] = next_file

    # --------------------------------------------------------------------------
    def stop_simulation(self, *args, **kwargs) -> bool:
        """Cancel a simulation if its prediction score is below the threshold."""
        return kwargs.get("prediction", 1.0) < self.prediction_threshold

    # --------------------------------------------------------------------------
    async def finalize_results(self):
        """Advance to the next iteration or shut down when the max is reached.

        On completion, re-queues the next batch of simulations (pdb_file=None
        so the simulation task uses restart files from the previous iteration).
        Signals dependent workflows after the first complete iteration.
        """
        self.stage_idx += 1

        self.logger.info(
            f"Iteration {self.stage_idx} complete — signaling downstream workflows",
            component=self.name,
        )
        # for _ in range(3):
        await self._signal_ready()

        if self.stage_idx == self.experiment_config.max_iteration:
            self.shutting_down.set()
            self.run_workflow = False
            return

        # With train_after_fraction < 1, training started while sims of this
        # iteration were still running: let them finish (or fail) before their
        # indices are queued again, or the next iteration would run them twice.
        await self._wait_for_iteration_sims()

        # The next iteration re-runs sims 0..num_sims-1, so it starts its counts
        # (and retries) afresh: completed_sims is a set of those same indices and
        # would otherwise never grow past num_sims.
        self.completed_sims.clear()
        self.failed_sims.clear()
        self._retry_counts.clear()
        for sim_idx in range(self.num_sims):
            await self.sim_task_queue.put({"sim_idx": sim_idx})
            self.sim_inputs[sim_idx] = None

    # --------------------------------------------------------------------------
    async def add_sims_to_queue(self, resubmitted_sims):
        """Re-queue sims to run again: DDSimManager calls this for a failed sim
        (up to max_retries times).  It used to do nothing, so a failed sim was
        never re-run nor counted, and training waited for it forever.

        The sim keeps its input (sim_inputs): its initial PDB in the first
        iteration, None (restart files) in later ones.  New iterations are
        queued by finalize_results().
        """
        for sim_idx in resubmitted_sims:
            if sim_idx not in self.sim_inputs:
                raise ValueError(f"Unable to add sim {sim_idx} to queue")
            await self.sim_task_queue.put({"sim_idx": sim_idx})
            self.logger.info(
                f"Re-added sim {sim_idx} to the queue", component=self.name
            )

    # --------------------------------------------------------------------------
    async def _wait_for_iteration_sims(self, poll: float = 1.0) -> None:
        """Wait until every sim of this iteration has completed or failed."""
        while len(self.completed_sims) + len(self.failed_sims) < self.num_sims:
            await asyncio.sleep(poll)

    # --------------------------------------------------------------------------
    async def check_train_status(self):
        """Return True when enough sims of this iteration have completed to train.

        Triggers after `_train_after_fraction` of sims complete (default: all),
        so prediction/cancel can fire while remaining sims are still running.
        finalize_results() resets the counts for each new iteration.
        """
        threshold = max(1, int(self.num_sims * self._train_after_fraction))
        return len(self.completed_sims) + len(self.failed_sims) >= threshold

    # --------------------------------------------------------------------------
    def _init_update_config(self, cfg):
        """Set shared experiment-level fields on a stage's task_config."""
        exp = self.experiment_config
        cfg.task_config.experiment_directory = exp.experiment_directory
        cfg.task_config.node_local_path = exp.node_local_path

    # --------------------------------------------------------------------------
    def register_tasks(self):
        """Register all workflow stages as asyncflow executable tasks.

        Each task function builds a shell command from its stage config and
        returns it for execution by the asyncflow backend.  Stages registered:
        simulation, aggregation (optional), training, agent (inference),
        and model selection.

        When GPU policies are present, one simulation function is registered
        per GPU and tasks are distributed round-robin across them.
        """

        def _update_stage_config(stage_api, cfg, task_idx=0):
            """Write per-task YAML config and build the shell command."""
            output_path = stage_api.task_dir(self.stage_idx, task_idx, mkdir=True)
            assert output_path is not None
            cfg.task_config.stage_idx = self.stage_idx
            cfg.task_config.task_idx = task_idx
            cfg.task_config.output_path = output_path
            cfg_path = stage_api.config_path(self.stage_idx, task_idx)
            assert cfg_path is not None
            cfg.task_config.dump_yaml(cfg_path)
            str_argument = " ".join(str(argument) for argument in cfg.arguments)
            cmd = f"{cfg.executable} {str_argument} -c {cfg_path.as_posix()} "
            return output_path, cmd

        stage_config = self.stage_config
        api = self.api

        # --- Simulation ---
        @self.flow.executable_task(capture_stdio=True)
        async def simulation(**kwargs):
            cfg = stage_config["molecular_dynamics_stage"]
            sim_idx = kwargs["sim_inputs"]["sim_idx"]
            cfg.task_config.pdb_file = self.sim_inputs[sim_idx]
            stage_api = api.molecular_dynamics_stage
            _, cmd = _update_stage_config(stage_api, cfg, sim_idx)
            return cmd

        self.simulation = simulation

        # --- Aggregation (optional) ---
        if not self.skip_aggregation:

            @self.flow.executable_task(capture_stdio=True)
            async def aggregation():
                cfg = stage_config["aggregation_stage"]
                stage_api = api.aggregation_stage
                _, cmd = _update_stage_config(stage_api, cfg, task_idx=0)
                return cmd

            self.aggregation = aggregation
        else:
            self.aggregation = None

        # --- Training ---
        # Training runs as a direct asyncio subprocess on the head process so
        # that it inherits the full environment and GPU access.
        tf_gpu_wrapper = self.tf_gpu_wrapper

        async def training():
            cfg = stage_config["machine_learning_stage"]
            stage_api = api.machine_learning_stage
            output_path, cmd = _update_stage_config(stage_api, cfg, task_idx=0)
            cfg.task_config.model_tag = stage_api.unique_name(output_path)
            if self.stage_idx > 0:
                cfg.task_config.init_weights_path = None
            await self._run_stage("training", f"{tf_gpu_wrapper} {cmd}")

        self.training = training

        # --- Agent (inference / active learning) ---
        # The agent stage runs as a direct asyncio subprocess with CPU-only
        # execution to avoid interfering with ongoing GPU simulations.
        tf_cpu_wrapper = self.tf_cpu_wrapper

        async def agent_stage():
            cfg = stage_config["agent_stage"]
            stage_api = api.agent_stage
            _, cmd = _update_stage_config(stage_api, cfg, task_idx=0)
            await self._run_stage("agent", f"{tf_cpu_wrapper} {cmd}")

        async def evaluate_simulations():
            await agent_stage()
            # Sims not scored by the LOF agent are left out of sim_predictions so
            # cancel_sims() / stop_simulation() does not kill them: a missing score
            # means the agent hasn't evaluated that sim yet, not that it is bad.

        self.evaluate_simulations = evaluate_simulations

        # --- Model selection ---
        @self.flow.executable_task(capture_stdio=True)
        async def selection():
            cfg = stage_config["model_selection_stage"]
            stage_api = api.model_selection_stage
            _, cmd = _update_stage_config(stage_api, cfg, task_idx=0)
            return cmd

        self.selection = selection

    # --------------------------------------------------------------------------
    async def _run_stage(self, stage: str, full_cmd: str) -> None:
        """Run a training or agent command on the head process.  A non-zero exit
        is re-run up to max_retries times, then raises StageFailedError: the
        workflow used to log it and carry on without a model."""
        for attempt in range(self.max_retries + 1):
            proc = await asyncio.create_subprocess_shell(
                full_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            stdout, _ = await proc.communicate()
            if stdout:
                print(stdout.decode(), end="", flush=True)
            if proc.returncode == 0:
                return
            if attempt < self.max_retries:
                self.logger.warning(
                    f"{stage} failed with exit code {proc.returncode} "
                    f"(attempt {attempt + 1}/{self.max_retries + 1}, re-running)",
                    component=self.name,
                )
        raise StageFailedError(
            f"{self.name}: {stage} failed {self.max_retries + 1} time(s), "
            f"last exit code {proc.returncode}: {full_cmd}"
        )

    # --------------------------------------------------------------------------
    async def train_model(self):
        """Execute one training iteration: aggregate, train, select best model."""
        if not self.completed_sims:
            # every sim of this iteration failed (on every attempt): training
            # would find no MD data
            raise StageFailedError(
                f"{self.name}: no simulation of iteration {self.stage_idx + 1}"
                f" completed ({len(self.failed_sims)} failed on every attempt);"
                " see their .stderr files in the asyncflow session directory"
            )
        self.iteration += 1
        if self.debug:
            self.logger.task_started(f"Iteration {self.iteration}", component=self.name)
            self.logger.info(
                f"{len(self.registered_sims)} simulation(s) running....",
                component=self.name,
            )

        if self.aggregation:
            await self.aggregation()

        await self.training()
        if self.debug:
            self.logger.task_completed(
                f"Iteration {self.iteration}", component=self.name
            )

        await self.selection()

    # --------------------------------------------------------------------------
    async def post_process_sim(self, sim_idx):
        del self.sim_inputs[sim_idx]

    # --------------------------------------------------------------------------
    async def close(self):
        pass

    # --------------------------------------------------------------------------
    async def stop(self):
        """Alias for close(), can be used for external termination."""
        await self.close()
