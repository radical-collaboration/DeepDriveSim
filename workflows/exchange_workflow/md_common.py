"""Settings shared by simulation.py and exchange.py: where GROMACS keeps its
force fields, and which OpenMM platform to run on."""

from __future__ import annotations

import os

from openmm import Platform

# Directory with the GROMACS force fields (amber99sb-ildn.ff/, ...) that the
# topology #includes: config `gromacs_top_dir`, else $GMXDATA/top (set by
# GROMACS's GMXRC), else the GROMACS module on Delta.
DELTA_GROMACS_TOP = (
    "/sw/rh9.4/spack/v1.0.0/sw/linux-x86_64_v2/gromacs-2025.2-64mhcw3/share/gromacs/top"
)


def gromacs_top_dir(configured: str | None = None) -> str:
    if configured:
        return str(configured)
    if os.environ.get("GMXDATA"):
        return os.path.join(os.environ["GMXDATA"], "top")
    return DELTA_GROMACS_TOP


def platform_and_properties(name: str | None) -> tuple:
    """(Platform, properties) for Simulation().

    The platform is the config's `platform`, else $OPENMM_DEFAULT_PLATFORM (set
    by delta_gpu_sbatch.sh to OpenCL), else None: OpenMM picks the fastest
    platform that loads on the node.  Mixed precision applies to GPU platforms
    only; resolving the variable here (rather than leaving it to OpenMM) keeps
    mixed precision when it names a GPU platform.
    """
    name = name or os.environ.get("OPENMM_DEFAULT_PLATFORM") or None
    if not name:
        return None, {}
    platform = Platform.getPlatformByName(name)
    props = {"Precision": "mixed"} if name in ("CUDA", "OpenCL", "HIP") else {}
    return platform, props


def make_simulation(topology, system, integrator, platform_name: str | None):
    from openmm.app import Simulation

    platform, props = platform_and_properties(platform_name)
    if platform is None:
        return Simulation(topology, system, integrator)
    return Simulation(topology, system, integrator, platform, props)


# Langevin friction used by the replicas and by the exchange step (which only
# swaps coordinates and re-saves checkpoints, but should not differ).
FRICTION_PER_PS = 0.5
