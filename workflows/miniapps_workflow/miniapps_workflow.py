"""MiniApps workflow — Dragon/asyncflow backend, Delta HPC."""

import asyncio
import os
import shutil
import sys
import time
from pathlib import Path

import yaml

from ddsim.ddsim_manager import DDSimManager

try:
    from rhapsody.telemetry import define_event
    from rhapsody.telemetry.events import make_event

    MiniAppsStageTimer = define_event(
        "ddsim.MiniAppsStageTimer",
        replica=str,
        stage=str,
        iteration=int,
        duration_ms=float,
    )
except ImportError:
    define_event = None
    make_event = None
    MiniAppsStageTimer = None


class SteeringTaskError(RuntimeError):
    """A training, selection or prediction task failed on every attempt."""


class MiniAppsWorkflow(DDSimManager):
    """MiniApps workflow — Dragon/asyncflow backend.

    Training, selection and prediction are re-run up to ``max_retries`` times; if
    one still fails, the replica stops with ``SteeringTaskError``.  Training reads
    the early checkpoint of a sim that has completed; selection and prediction read
    the model training wrote, and selection writes to its own directory, so none of
    them depends on a particular sim having finished (a sim killed by prediction
    never writes its final output).
    """

    def __init__(self, config: dict = None, **kwargs):
        cfg = config or {}
        super().__init__(name=kwargs.get("name", "miniapps"))
        self.debug = config.get("debug", False)

        self.flow = kwargs.get("asyncflow", None)
        self.telemetry = kwargs.get("telemetry", None)
        self._on_ready = kwargs.get("on_ready", None)
        self._data_ready_signaled = False
        self.miniapps_data_ready = int(cfg.get("miniapps_data_ready", 3))
        self.sleep_time = int(cfg.get("sleep_time", 20))
        # How many new completed sims (since last training run) to wait for.
        # Defaults to miniapps_data_ready so a single key covers both uses.
        # Note: completed_sims counts both normally-finished and
        # prediction-cancelled sims; set train_every_n_sims explicitly to
        # count only data-producing sims if that distinction matters.
        self.train_every_n_sims = int(
            cfg.get("train_every_n_sims", cfg.get("miniapps_data_ready", 3))
        )
        self._sims_at_last_train = 0

        # Absolute, so the task commands do not depend on the folder a task is
        # started in: Dragon does not start tasks in the launcher's folder, and a
        # relative path made sims and training use different directories.
        _home_base = (
            Path(kwargs.get("home_dir", cfg.get("home_dir", Path.home() / "MiniApps")))
            .expanduser()
            .resolve()
        )
        self.home_dir = self._ensure_dir(_home_base / self.name)
        self.clean_dir(self.home_dir)

        self.sim_output_dir = self._ensure_dir(self.home_dir / "sim_output")
        self.model_dir = self._ensure_dir(self.home_dir / "model_output" / "train")
        self.prediction_dir = self._ensure_dir(
            self.home_dir / "model_output" / "predict"
        )
        self.selection_dir = self._ensure_dir(self.home_dir / "model_output" / "select")

        _default_src = str(Path(__file__).parent)
        self.src_dir = cfg.get("src_dir") or _default_src

        _default_exe = os.path.expandvars(cfg.get("executable") or "") or sys.executable

        def _exe(key):
            val = cfg.get(key)
            return os.path.expandvars(val) if val else _default_exe

        self.sim_executable = _exe("sim_executable")
        self.train_executable = _exe("train_executable")
        self.predict_executable = _exe("predict_executable")
        self.selection_executable = _exe("selection_executable")

        self.prediction_file = self.home_dir / "predictions.yaml"

        self.max_sim_batch = int(cfg.get("max_sim_batch", 4))
        self.training_cores = int(cfg.get("training_cores", 1))
        self.sim_batch_size = self.max_sim_batch + self.training_cores
        self.max_retries = int(cfg.get("max_retries", 2))
        self.free_resources_for_train = bool(cfg.get("free_resources_for_train", True))

        self.call_cancel_simulations = True
        self.call_finalize_results = True
        self.call_evaluate_simulations = True
        # post_process_sim records the sims that ran to the end (finished_sims)
        self.call_post_process_sim = True
        self.finished_sims: set = set()
        # set when a round has no completed sim to train on: prediction is skipped
        self._skip_round = False

        self.total_num_sim = int(cfg.get("total_num_sim", 25))
        self.sims_per_selection = int(cfg.get("sims_per_selection", 2))
        self.max_total_sims = int(cfg.get("max_total_sims", self.total_num_sim * 3))
        # Sims whose prediction score is below this threshold are cancelled.
        self.prediction_threshold = float(cfg.get("prediction_threshold", 0.5))
        self.iteration = 0
        self.phase = int(cfg.get("phase", 0))
        self.num_step = int(cfg.get("num_step", 1000))
        self.num_epochs = int(cfg.get("num_epochs", 1000))
        self.num_mult = int(cfg.get("num_mult", 1))
        self.retrain_model = True
        self.sim_predictions = {}

        self.clean_unregistered_sims = bool(cfg.get("clean_unregistered_sims", False))
        self.engine = cfg.get("engine", "concurrent")
        if self.engine != "concurrent":
            # Dragon places training on its own GPU (gpu_id): cancelling a running
            # sim would only lose its work (config: "no effect on Dragon")
            self.free_resources_for_train = False
        self.gpus_per_node = int(cfg.get("gpus_per_node", 4))
        # GPU reserved for training/inference on this node.
        # Set per-replica (e.g. gpu_id: 0 for replica 0, gpu_id: 1 for replica 1)
        # so each replica's training/inference task stays on its own GPU.
        self.gpu_id = int(cfg.get("gpu_id", 0))

        self.register_tasks()
        self.sim_inputs = {}

    # --------------------------------------------------------------------------
    @staticmethod
    def _ensure_dir(path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def clean_dir(dir_name):
        dir_path = Path(dir_name)
        if dir_path.exists() and dir_path.is_dir():
            shutil.rmtree(dir_path)

    def _emit_stage(self, stage: str, duration_ms: float) -> None:
        if self.telemetry is None or MiniAppsStageTimer is None:
            return
        self.telemetry.emit(
            make_event(
                MiniAppsStageTimer,
                session_id=self.telemetry.session_id,
                backend=self.engine,
                replica=self.name,
                stage=stage,
                iteration=self.iteration,
                duration_ms=duration_ms,
            )
        )

    # --------------------------------------------------------------------------
    def _sim_cmd(self, sim_idx: int) -> str:
        args = (
            f"--data_root_dir {self.sim_output_dir} "
            f"--instance_index {sim_idx} "
            f"--phase {self.phase} "
            f"--num_step {self.num_step} "
        )
        return f"{self.sim_executable} {self.src_dir}/simulation.py {args}"

    def _training_cmd(self) -> str:
        args = (
            f"--data_root_dir {self.sim_output_dir} "
            f"--model_dir {self.model_dir} "
            f"--instance_index {self.iteration} "
            f"--sim_index {self.data_sim()} "
            f"--phase {self.phase} "
            f"--num_epochs {self.num_epochs}"
        )
        return f"{self.train_executable} {self.src_dir}/training.py {args}"

    def _prediction_cmd(self) -> str:
        args = (
            f"--data_root_dir {self.sim_output_dir} "
            f"--model_dir {self.prediction_dir} "
            f"--train_dir {self.model_dir} "
            f"--instance_index {self.iteration} "
            f"--iteration {self.iteration} "
            f"--phase {self.phase} "
            f"--num_epochs {self.num_epochs} "
            f"--num_mult_outlier 1 "
            f"--num_mult {self.num_mult} "
            f"--output_file {self.prediction_file}"
        )
        return f"{self.predict_executable} {self.src_dir}/agent.py {args}"

    def _selection_cmd(self) -> str:
        args = (
            f"--data_root_dir {self.sim_output_dir} "
            f"--model_dir {self.model_dir} "
            f"--output_dir {self.selection_dir} "
            f"--instance_index {self.iteration} "
            f"--phase {self.phase}"
        )
        return f"{self.selection_executable} {self.src_dir}/selection.py {args}"

    def data_sim(self):
        """The sim whose early checkpoint training reads: sim ``iteration`` when it
        has finished, else the latest that has.  A sim killed by prediction counts
        only when no sim ran to the end; its checkpoint was written before it was
        scored.  None when no sim has completed."""
        for done in (self.finished_sims, self.completed_sims):
            if self.iteration in done:
                return self.iteration
            if done:
                return max(done)
        return None

    async def _steer(self, stage, task):
        """Run a training, selection or prediction task, re-running it up to
        max_retries times; raise SteeringTaskError if every attempt fails."""
        for attempt in range(self.max_retries + 1):
            try:
                return await task()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if attempt == self.max_retries:
                    raise SteeringTaskError(
                        f"{self.name}: {stage} failed {attempt + 1} time(s): {exc}"
                    ) from exc
                self.logger.warning(
                    f"{stage} failed (attempt {attempt + 1}"
                    f"/{self.max_retries + 1}, re-running): {exc}",
                    component=self.name,
                )

    # --------------------------------------------------------------------------
    def register_tasks(self):
        # Build engine-specific task descriptions.
        # Dragon pins GPU affinity via Policy: GPU 0 reserved for training/prediction,
        # remaining GPUs shared among simulations.
        # Concurrent backend uses plain cpus/gpus counts.
        if self.engine == "dragon":
            from dragon.infrastructure.policy import Policy

            # Each replica pins its training/inference to self.gpu_id so
            # multiple replicas on the same node each use a different GPU.
            _train_gpu = [self.gpu_id]
            # Simulations use every GPU except the training/inference one.
            # If gpus_per_node == 1 there is no spare GPU; pass an empty
            # affinity list so Dragon schedules simulations freely.
            _sim_gpus = [g for g in range(self.gpus_per_node) if g != self.gpu_id]
            _sim_policy = Policy(gpu_affinity=_sim_gpus) if _sim_gpus else Policy()
            _sim_desc = {"process_template": {"policy": _sim_policy}}
            _train_desc = {
                "process_template": {"policy": Policy(gpu_affinity=_train_gpu)}
            }
            # Inference shares the training GPU (same intent on Dragon and
            # Concurrent: both run inference on GPU).
            # training_cores controls Concurrent CPU slots; on Dragon, CPU
            # pinning would require Policy(cpu_affinity=[...]) — not wired.
            _pred_desc = {
                "process_template": {"policy": Policy(gpu_affinity=_train_gpu)}
            }
        else:
            _sim_desc = {"cpus": 1}
            # training_cores reserves CPU slots; gpus: 1 matches Dragon intent
            # (inference and training both run on GPU).
            _train_desc = {"cpus": self.training_cores, "gpus": 1}
            _pred_desc = {"cpus": 1, "gpus": 1}

        # ── Simulation ────────────────────────────────────────────────────────
        @self.flow.executable_task(capture_stdio=True)
        async def simulation(task_description=_sim_desc, **kwargs):
            sim_idx = kwargs["sim_inputs"]["sim_idx"]
            return self._sim_cmd(sim_idx)

        self.simulation = simulation

        # ── Training ──────────────────────────────────────────────────────────
        @self.flow.executable_task(capture_stdio=True)
        async def training(task_description=_train_desc):
            return self._training_cmd()

        self.training = training

        # ── Prediction ────────────────────────────────────────────────────────
        @self.flow.executable_task(capture_stdio=True)
        async def prediction(task_description=_pred_desc):
            return self._prediction_cmd()

        self.prediction = prediction

        # ── Selection ─────────────────────────────────────────────────────────
        if self.engine == "dragon":
            # One process, no GPU (as #36 does for the other tasks).
            _sel_desc = {"process_template": {"policy": Policy()}}
        else:
            _sel_desc = {"cpus": 1}

        @self.flow.executable_task(capture_stdio=True)
        async def selection(task_description=_sel_desc):
            return self._selection_cmd()

        self.selection = selection

    # --------------------------------------------------------------------------
    async def evaluate_simulations(self):
        if self._skip_round:  # no model was trained this round
            self._skip_round = False
            self.sim_predictions = {}
            return
        t = time.time()
        await self._steer("prediction", self.prediction)
        self._emit_stage("prediction", (time.time() - t) * 1000)
        try:
            with open(self.prediction_file) as f:
                predictions = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError) as exc:
            self.logger.error(
                f"Prediction file missing or unreadable: {exc} — no sims cancelled",
                component=f"{self.name}-predict",
            )
            predictions = {}
        self.sim_predictions = predictions

    def stop_simulation(self, *args, **kwargs) -> bool:
        """Cancel simulation if its prediction score is below the threshold."""
        return kwargs.get("prediction", 0.0) < self.prediction_threshold

    async def init_sim_queue(self):
        for sim_idx, s in enumerate(range(self.total_num_sim)):
            await self.sim_task_queue.put({"sim_idx": sim_idx})
            self.sim_inputs[sim_idx] = s

    async def add_sims_to_queue(self, resubmitted_sims):
        for sim_idx in resubmitted_sims:
            await self.sim_task_queue.put({"sim_idx": sim_idx})
            self.logger.info(
                f"Re-added Sim {sim_idx} back the queue", component=self.name
            )
            if sim_idx not in self.sim_inputs:
                raise ValueError(f"Unable to add sim {sim_idx} to queue")

    async def check_train_status(self):
        n_new = len(self.completed_sims) - self._sims_at_last_train
        if n_new >= self.train_every_n_sims:
            return True
        # Safety: if nothing is running or queued, no new data will ever arrive.
        if not self.has_pending_work():
            return True
        self.logger.info(
            f"Waiting for training data: {n_new}/{self.train_every_n_sims} new sims.",
            component=self.name,
        )
        return False

    async def train_model(self):
        if not self.completed_sims:
            # every sim so far failed (nothing is left running, or training would
            # still be waiting): nothing to train on, so finalize_results ends
            self.logger.warning(
                "No completed simulation to train on", component=self.name
            )
            self._skip_round = True
            return
        self._sims_at_last_train = len(self.completed_sims)
        self.iteration += 1
        if self.debug:
            self.logger.info(
                f"\nTraining Iteration {self.iteration}", component=self.name
            )
            self.logger.info(
                f"{len(self.registered_sims)} simulation(s) running....",
                component=self.name,
            )
        t = time.time()
        await self._steer("training", self.training)
        self._emit_stage("training", (time.time() - t) * 1000)
        if self.debug:
            self.logger.task_completed("Training Completed", component=self.name)

        # Selection: AI output seeds new simulations (emulated — selection.py
        # reads the trained model and writes candidate starting points to
        # model_output/select/, but new indices are the driver here).
        await self._steer("selection", self.selection)
        if self.debug:
            self.logger.task_completed("Selection Completed", component=self.name)
        if self.total_num_sim >= self.max_total_sims:
            if self.debug:
                self.logger.info(
                    f"max_total_sims ({self.max_total_sims}) reached;"
                    " no new sims seeded",
                    component=self.name,
                )
            return
        n_new = min(self.sims_per_selection, self.max_total_sims - self.total_num_sim)
        start = self.total_num_sim
        for i in range(n_new):
            sim_idx = start + i
            await self.sim_task_queue.put({"sim_idx": sim_idx})
            self.sim_inputs[sim_idx] = sim_idx
        self.total_num_sim += n_new
        if self.debug:
            self.logger.info(
                f"Selection seeded {n_new} new sim(s)"
                f" (total_num_sim → {self.total_num_sim})",
                component=self.name,
            )

    async def _signal_ready(self) -> None:
        if self._on_ready is not None:
            result = self._on_ready()
            if asyncio.iscoroutine(result):
                await result

    async def finalize_results(self):
        n_done = len(self.completed_sims) + len(self.failed_sims)
        if not self._data_ready_signaled and n_done >= self.miniapps_data_ready:
            self._data_ready_signaled = True
            if self.debug:
                self.logger.info(
                    f"{n_done} sims completed"
                    " — signaling ready for downstream workflows",
                    component=self.name,
                )
            await self._signal_ready()
        if n_done >= self.total_num_sim:
            self.shutting_down.set()
            self.run_workflow = False
            self.logger.info("All sim have completed...", component=self.name)
        else:
            if self.debug:
                self.logger.info(
                    f"sim {n_done} out of {self.total_num_sim} have completed...",
                    component=self.name,
                )

    async def post_process_sim(self, sim_idx):
        self.finished_sims.add(sim_idx)

    async def close(self):
        # Temporary cleanup to test campaign manager and aid Disk quota exceeded.
        # A run that did not finish (it failed or was stopped), or whose sims
        # failed on every attempt, keeps its outputs for debugging:
        # finalize_results sets run_workflow False only at the end.
        if self.run_workflow:
            self.logger.info(
                f"Run did not finish: keeping {self.home_dir}", component=self.name
            )
            return
        if self.failed_sims:
            self.logger.info(
                f"{len(self.failed_sims)} sim(s) failed on every attempt: "
                f"keeping {self.home_dir}",
                component=self.name,
            )
            return
        if self.home_dir.exists():
            shutil.rmtree(self.home_dir, ignore_errors=True)
            self.logger.info(
                f"Removed home directory: {self.home_dir}", component=self.name
            )

    async def stop(self):
        await self.close()
