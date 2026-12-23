"""Common rendering contract over the selected Gaussian implementation."""
from argparse import ArgumentParser
import ast
import math
import sys

import torch

from pipeline_algorithms import RECONSTRUCTORS


def model_config(path):
    value = ast.parse(path.read_text().strip(), mode="eval").body
    if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Name) or value.func.id != "Namespace" or value.args:
        raise ValueError("Expected a Gaussian model Namespace in cfg_args")
    return {item.arg: ast.literal_eval(item.value) for item in value.keywords if item.arg}


class GaussianRenderer:
    """Load a checkpoint and use the same renderer for evaluation and refinement."""
    def __init__(self, ply, width, height, config, algorithm):
        backend = RECONSTRUCTORS[algorithm]
        sys.path.insert(0, str(backend.repository))
        from arguments import PipelineParams
        from gaussian_renderer import GaussianModel
        from scene.cameras import MiniCam
        from utils.graphics_utils import getProjectionMatrix

        parser = ArgumentParser(add_help=False)
        pipeline = PipelineParams(parser)
        if backend.renderer == "fastgs":
            from arguments import OptimizationParams
            from gaussian_renderer import render_fastgs
            optimization = OptimizationParams(parser)
            parsed = parser.parse_args([])
            multiplier = optimization.extract(parsed).mult
            self.render_impl = lambda camera: render_fastgs(camera, self.cloud, self.pipeline, self.background, multiplier)
        else:
            from gaussian_renderer import render
            parsed = parser.parse_args([])
            self.render_impl = lambda camera: render(camera, self.cloud, self.pipeline, self.background)
        self.pipeline = pipeline.extract(parsed)
        self.camera_type, self.projection = MiniCam, getProjectionMatrix
        self.width, self.height = width, height
        self.cloud = GaussianModel(config["sh_degree"], optimizer_type="default")
        self.cloud.load_ply(str(ply))
        if not len(self.cloud.get_xyz) or not torch.isfinite(self.cloud.get_xyz).all():
            raise ValueError("Invalid or empty Gaussian model")
        self.background = torch.full((3,), 1.0 if config.get("white_background") else 0.0, device="cuda")

    def camera(self, row):
        view = torch.eye(4, device="cuda")
        view[:3, :] = torch.as_tensor(row["world_to_camera"], device="cuda")
        transform = view.T.contiguous()
        intrinsics = row["intrinsics"]
        fovx = 2 * math.atan(self.width / (2 * intrinsics[0][0]))
        fovy = 2 * math.atan(self.height / (2 * intrinsics[1][1]))
        projection = self.projection(0.01, 100.0, fovx, fovy).T.cuda()
        return self.camera_type(self.width, self.height, fovy, fovx, 0.01, 100.0, transform, transform @ projection)

    def render(self, camera):
        return self.render_impl(camera)["render"]

    @torch.no_grad()
    def image(self, row):
        from PIL import Image
        pixels = self.render(self.camera(row)).clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(pixels)
