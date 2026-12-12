"""Shipped workflow configs: the DDMD template parses and, once
delta_gpu_sbatch.sh fills its placeholders, is a valid ExperimentConfig; no
shipped file points at one person's directories (GMVAE files are out of scope)."""

import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO / "workflows"
TEMPLATE = WORKFLOWS / "ddmd_workflow" / "data" / "lassen-keras-dbscan.yaml"
GMVAE = {"delta_cpu_sbatch_gmvae.sh", "config_gmvae.yaml", "lassen-pytorch-dbscan.yaml"}


def test_ddmd_template_parses_and_fills_in():
    text = TEMPLATE.read_text()
    yaml.safe_load(text)  # it had a terminal session pasted in: not YAML
    placeholders = set(re.findall(r"\$\{(\w+)\}", text))
    assert placeholders == {"EXPRMNT_DIR", "CONDA_ENV", "MD_HOME"}
    # what delta_gpu_sbatch.sh does with sed
    filled = (
        text.replace("${EXPRMNT_DIR}", "/w/exp")
        .replace("${CONDA_ENV}", "/w/ve")
        .replace("${MD_HOME}", "/w/DeepDriveSim/workflows/ddmd_workflow")
    )
    pytest.importorskip("pydantic")
    from workflows.ddmd_workflow.config import ExperimentConfig

    ExperimentConfig(**yaml.safe_load(filled))


def test_generated_config_is_not_tracked():
    """delta_gpu_sbatch.sh writes new_lassen-keras-dbscan.yaml on every run."""
    assert not (TEMPLATE.parent / "new_lassen-keras-dbscan.yaml").exists() or (
        "new_lassen-keras-dbscan.yaml" in (REPO / ".gitignore").read_text()
    )


@pytest.mark.parametrize(
    "path",
    sorted(
        p
        for p in WORKFLOWS.rglob("*")
        if p.suffix in {".yaml", ".yml", ".sh", ".txt"}
        and p.name not in GMVAE
        and "gmvae" not in p.parts
        and p.name != "new_lassen-keras-dbscan.yaml"
        # covered by test_exchange_workflow.py (fix/exchange-workflow)
        and p.relative_to(WORKFLOWS).as_posix() != "exchange_workflow/config.yaml"
    ),
    ids=lambda p: str(p.relative_to(WORKFLOWS)),
)
def test_no_personal_paths(path):
    text = path.read_text(errors="ignore")
    assert not re.search(r"/projects/bblj/\w+|/work/nvme/bdyk/(?!\$USER)\w+", text)
