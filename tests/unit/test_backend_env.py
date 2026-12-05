"""run_workflow.py exports the backend it actually uses as DDSIM_BACKEND.

Subprocesses read it, e.g. the LOF agent (workflows/ddmd_workflow/agents/lof),
which must use n_jobs=1 under Dragon.  Dragon is also the default when the
variable is unset, and Concurrent is used when Dragon cannot be imported, so
the variable must name the resolved backend, not just echo the input.
"""

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("radical.asyncflow", reason="radical.asyncflow not installed")

from workflows.ddmd_workflow import run_workflow  # noqa: E402


def _run(monkeypatch, env_value, dragon_available):
    if env_value is None:
        monkeypatch.delenv("DDSIM_BACKEND", raising=False)
    else:
        monkeypatch.setenv("DDSIM_BACKEND", env_value)

    backends = MagicMock()
    backends.ConcurrentExecutionBackend = AsyncMock(return_value="concurrent-backend")
    if dragon_available:
        backends.DragonExecutionBackend = AsyncMock(return_value="dragon-backend")
    else:
        del backends.DragonExecutionBackend  # `from ... import` raises ImportError

    flow = MagicMock(shutdown=AsyncMock())
    with (
        patch.dict("sys.modules", {"rhapsody.backends": backends}),
        patch.object(
            run_workflow,
            "load_config",
            return_value={"telemetry": False, "num_replicas": 0},
        ),
        patch.object(
            run_workflow.WorkflowEngine, "create", AsyncMock(return_value=flow)
        ) as create,
    ):
        import asyncio

        asyncio.run(run_workflow.run_ddmd("config.yaml"))
    return os.environ.get("DDSIM_BACKEND"), create.await_args.args[0]


@pytest.mark.parametrize(
    "env_value, dragon_available, expected",
    [
        (None, True, "dragon"),  # the usual case: unset, Dragon by default
        ("dragon", True, "dragon"),
        (None, False, "concurrent"),  # Dragon not installed: the fallback
        ("concurrent", True, "concurrent"),
    ],
)
def test_ddsim_backend_names_the_backend_in_use(
    monkeypatch, env_value, dragon_available, expected
):
    exported, engine_backend = _run(monkeypatch, env_value, dragon_available)
    assert exported == expected
    assert engine_backend == f"{expected}-backend"
