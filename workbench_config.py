"""Shared paths for the CLI, browser dashboard, and reconstruction workers."""
import argparse
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def path_from_env(name, default):
    return Path(os.environ.get("WORKBENCH_" + name) or default).expanduser().absolute()


DEPS = path_from_env("DEPS", ROOT / ".deps")
VGGT_REPO = path_from_env("VGGT_REPO", DEPS / "vggt")
VGGT_WEIGHTS = path_from_env("VGGT_WEIGHTS", DEPS / "models/VGGT-1B/model.pt")
VGGT_PYTHON = path_from_env("VGGT_PYTHON", DEPS / "vggt-env/bin/python")
FASTGS_REPO = path_from_env("FASTGS_REPO", DEPS / "FastGS")
FASTGS_PYTHON = path_from_env("FASTGS_PYTHON", DEPS / "fastgs-env/bin/python")
FRAME_ROOT = path_from_env("FRAME_ROOT", ROOT / "data/frames_3dgs")
DIFIX_REPO = path_from_env("DIFIX_REPO", DEPS / "Difix3D")
DIFIX_RUNTIME = path_from_env("DIFIX_RUNTIME", ROOT / "repair.difix_ref/runtime")
DIFIX_WEIGHTS = path_from_env("DIFIX_WEIGHTS", DEPS / "models/difix_ref")
DIFIX_PYTHON = path_from_env("DIFIX_PYTHON", FASTGS_PYTHON)
ROS_SETUP = path_from_env("ROS_SETUP", "/opt/ros/jazzy/setup.bash")
SIBR = path_from_env("SIBR", DEPS / "SIBR_gaussianViewer_app")


if __name__ == "__main__":
    paths = {
        "vggt-python": VGGT_PYTHON,
        "vggt-weights": VGGT_WEIGHTS,
        "fastgs-python": FASTGS_PYTHON,
        "fastgs-repo": FASTGS_REPO,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", choices=paths)
    print(paths[parser.parse_args().path])
