"""Catalog and configuration for independently selectable pipeline stages."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess

import workbench_config as config


@dataclass(frozen=True)
class Algorithm:
    name: str
    description: str
    python: Path | None = None
    repository: Path | None = None
    files: tuple = ()
    modules: tuple = ()
    renderer: str | None = None

    def missing(self):
        paths = self.files + ((self.python,) if self.python else ())
        missing = [str(path) for path in paths if not path.is_file()]
        if not missing:
            missing.extend(f"{self.python}: {module}" for module in self.modules
                           if not has_module(self.python, module))
        return missing


@lru_cache(maxsize=16)
def has_module(python, module):
    """A lightweight dependency check using the algorithm's own interpreter."""
    try:
        result = subprocess.run(
            [str(python), "-c", f"import importlib.util; raise SystemExit(importlib.util.find_spec({module!r}) is None)"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


PREPROCESSORS = {
    "vggt": Algorithm("VGGT", "基于前馈视觉几何估计相机与初始点云。",
                      config.VGGT_PYTHON, files=(config.VGGT_WEIGHTS,)),
    "colmap": Algorithm("COLMAP", "CPU 特征提取、匹配及稀疏 SfM，要求足够的视角重叠。",
                        config.COLMAP_PYTHON, modules=("pycolmap", "scipy")),
}
RECONSTRUCTORS = {
    "fastgs": Algorithm("FastGS", "高效三维高斯优化，支持中间训练画面。",
                        config.FASTGS_PYTHON, config.FASTGS_REPO, (config.FASTGS_REPO / "render.py",),
                        ("diff_gaussian_rasterization_fastgs",), "fastgs"),
    "3dgs": Algorithm("3DGS", "IPC2 已有 3DGS 优化实现，使用标准高斯渲染接口。",
                       config.THREEDGS_PYTHON, config.THREEDGS_REPO,
                       (config.THREEDGS_REPO / "train.py", config.THREEDGS_REPO / "render.py"),
                       ("diff_gaussian_rasterization",), "3dgs"),
    "sds-gs": Algorithm("FastGS + SDS-GS", "生成 MambaVision 显著性热力图并用于 FastGS 损失加权。",
                         config.SDS_PYTHON, config.SDS_REPO,
                         (config.SDS_REPO / "train_time.py", config.SDS_REPO / "render.py",
                          config.SDS_MAP, config.SDS_WEIGHTS), ("mambavision", "diff_gaussian_rasterization_fastgs"), "fastgs"),
}

DIFIX_FILES = (config.DIFIX_WEIGHTS / "model_index.json",)
REPAIRS = {
    "none": Algorithm("不修复", "保留重建及原始评价结果。"),
    "full": Algorithm("Difix 整帧", "对留出视角渲染执行整帧扩散修复。", config.DIFIX_PYTHON, files=DIFIX_FILES),
    "selected": Algorithm("Difix 选区", "对留出视角渲染执行选区扩散修复。", config.DIFIX_PYTHON, files=DIFIX_FILES),
    "both": Algorithm("Difix 整帧 + 选区", "同时生成两种图像修复结果。", config.DIFIX_PYTHON, files=DIFIX_FILES),
    "difix3d": Algorithm("Difix3D 三维优化", "修复中间新视角并优化已有三维高斯模型。", config.DIFIX_PYTHON, files=DIFIX_FILES),
}


def catalog():
    def describe(group):
        items = []
        for identifier, algorithm in group.items():
            missing = algorithm.missing()
            items.append({"id": identifier, "name": algorithm.name, "description": algorithm.description,
                          "available": not missing, "missing": missing})
        return items
    return {"preprocessing": describe(PREPROCESSORS), "reconstruction": describe(RECONSTRUCTORS),
            "repair": describe(REPAIRS)}


def require_algorithm(group, identifier):
    if not isinstance(identifier, str) or identifier not in group:
        raise ValueError(f"未知算法：{identifier}")
    algorithm = group[identifier]
    missing = algorithm.missing()
    if missing:
        raise ValueError(f"{algorithm.name} 缺少运行环境：{', '.join(missing)}")
    return algorithm


def selection(preprocessing="vggt", reconstruction="fastgs", repair="none"):
    require_algorithm(PREPROCESSORS, preprocessing)
    require_algorithm(RECONSTRUCTORS, reconstruction)
    require_algorithm(REPAIRS, repair)
    return {"preprocessing": preprocessing, "reconstruction": reconstruction, "repair": repair}


def reconstruction_for(run):
    """Read a stage identifier while retaining compatibility with V1.0 results."""
    import json
    manifest = run / "pipeline.json"
    if not manifest.is_file():
        return "fastgs"
    return json.loads(manifest.read_text()).get("reconstruction", "fastgs")
