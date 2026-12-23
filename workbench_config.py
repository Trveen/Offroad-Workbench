"""Shared paths for the CLI, browser dashboard, and reconstruction workers."""
import argparse
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def path_from_env(name, default):
    return Path(os.environ.get("WORKBENCH_" + name) or default).expanduser().absolute()


DEPS = path_from_env("DEPS", ROOT / ".deps")
IPC2 = Path("/data/3DGS_Workspace")
VEHICLE = Path.home() / "baha-local-v1"
WORKSPACE = VEHICLE if (VEHICLE / "algorithms/vggt/checkpoints/model.pt").is_file() else IPC2
EXPERIMENT = WORKSPACE / "experiments/offroad_vggt_sds"


def installed_path(name, default, existing=None):
    """Prefer explicit paths, then local dependencies, then known deployments."""
    if os.environ.get("WORKBENCH_" + name):
        return path_from_env(name, default)
    if default.exists() or existing is None or not existing.exists():
        return default
    return existing


VGGT_REPO = installed_path("VGGT_REPO", DEPS / "vggt", WORKSPACE / "algorithms/vggt/repositories/vggt")
VGGT_WEIGHTS = installed_path("VGGT_WEIGHTS", DEPS / "models/VGGT-1B/model.pt", WORKSPACE / "algorithms/vggt/checkpoints/model.pt")
VGGT_PYTHON = installed_path("VGGT_PYTHON", DEPS / "vggt-env/bin/python", WORKSPACE / "algorithms/vggt/environment/bin/python")
FASTGS_REPO = installed_path("FASTGS_REPO", DEPS / "FastGS", WORKSPACE / "algorithms/fastgs/repositories/FastGS")
existing_fastgs_python = VGGT_PYTHON if WORKSPACE == VEHICLE else Path.home() / "ipc2-envs/mamgs/bin/python"
FASTGS_PYTHON = installed_path("FASTGS_PYTHON", DEPS / "fastgs-env/bin/python", existing_fastgs_python)
COLMAP_PYTHON = path_from_env("COLMAP_PYTHON", VGGT_PYTHON)
THREEDGS_REPO = installed_path("THREEDGS_REPO", DEPS / "3dgs", IPC2 / "algorithms/3dgs/repositories/gaussian-splatting-mam")
THREEDGS_PYTHON = installed_path("THREEDGS_PYTHON", DEPS / "3dgs-env/bin/python", Path.home() / "ipc2-envs/3dgs/bin/python")
SDS_REPO = installed_path("SDS_REPO", DEPS / "SDS-GS/FastGS", IPC2 / "algorithms/sds-gs/repositories/MambaVision/FastGS")
SDS_PYTHON = path_from_env("SDS_PYTHON", FASTGS_PYTHON)
SDS_MAP = installed_path("SDS_MAP", DEPS / "SDS-GS/map.py", IPC2 / "algorithms/sds-gs/scripts/map.py")
SDS_WEIGHTS = installed_path("SDS_WEIGHTS", DEPS / "models/mambavision_tiny_1k.pth.tar", IPC2 / "algorithms/sds-gs/checkpoints/mambavision_tiny_1k.pth.tar")
FRAME_ROOT = path_from_env("FRAME_ROOT", ROOT / "data/frames_3dgs")
DIFIX_REPO = installed_path("DIFIX_REPO", DEPS / "Difix3D", EXPERIMENT / "repair.difix_ref/upstream-difix")
DIFIX_RUNTIME = installed_path("DIFIX_RUNTIME", ROOT / "repair.difix_ref/runtime", EXPERIMENT / "repair.difix_ref/runtime")
DIFIX_WEIGHTS = installed_path("DIFIX_WEIGHTS", DEPS / "models/difix_ref", EXPERIMENT / "repair.difix_ref/weights")
DIFIX_PYTHON = path_from_env("DIFIX_PYTHON", FASTGS_PYTHON)
ROS_SETUP = installed_path("ROS_SETUP", Path("/opt/ros/jazzy/setup.bash"), Path("/opt/ros/humble/setup.bash"))
SIBR = installed_path("SIBR", DEPS / "SIBR_gaussianViewer_app", (VEHICLE / "tools/sibr/run-gaussian.sh" if WORKSPACE == VEHICLE else Path.home() / "sibr-reinstall/2026-11-04/run-gaussian.sh"))


if __name__ == "__main__":
    paths = {
        "vggt-python": VGGT_PYTHON,
        "vggt-weights": VGGT_WEIGHTS,
        "fastgs-python": FASTGS_PYTHON,
        "fastgs-repo": FASTGS_REPO,
        "pipeline-python": VGGT_PYTHON,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", choices=paths)
    print(paths[parser.parse_args().path])
