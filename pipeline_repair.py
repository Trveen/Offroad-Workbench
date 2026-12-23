"""Repair adapter commands used by the workstation for new and existing tasks."""
from pathlib import Path

from pipeline_algorithms import REPAIRS, require_algorithm
from workbench_config import DIFIX_PYTHON

ROOT = Path(__file__).resolve().parent
IMAGE_REPAIR_MODES = frozenset(("full", "selected", "both"))


def repair_available():
    return not REPAIRS["selected"].missing()


def image_repair_command(result, mode):
    if mode not in IMAGE_REPAIR_MODES:
        raise ValueError("请选择整帧、选区或两种 Difix 修复")
    require_algorithm(REPAIRS, mode)
    return [DIFIX_PYTHON, ROOT / "repair_difix.py", result, "--mode", mode]


def refinement_command(result, folder, checkpoint, mode="selected", views=12, steps=600):
    require_algorithm(REPAIRS, "difix3d")
    if mode not in ("full", "selected") or not 2 <= views <= 32 or not 3 <= steps <= 3000:
        raise ValueError("选择有效的修复模式、2–32 个伪视角与 3–3000 次优化")
    return [DIFIX_PYTHON, ROOT / "refine_difix3d.py", result, folder, "--base-ply", checkpoint,
            "--mode", mode, "--steps", str(steps), "--views", str(views)]
