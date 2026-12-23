"""Distill Difix-corrected intermediate views into a copy of a FastGS model."""
from argparse import ArgumentParser, Namespace
from functools import lru_cache
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from gaussian_backend import GaussianRenderer, model_config
from pipeline_algorithms import RECONSTRUCTORS, reconstruction_for
from workbench_config import DIFIX_PYTHON
from reconstruction_progress import publish_json
from repair_difix import blend_selected, repair_tools


def read_json(path):
    return json.loads(path.read_text())


def pseudo_cameras(training, excluded, count):
    from scipy.spatial.transform import Rotation, Slerp
    times = [row["timestamp_ns"] for row in training]
    excluded = set(excluded) | set(times)
    candidates = []
    for index, (first, second) in enumerate(zip(training, training[1:])):
        first_pose, second_pose = (np.asarray(row["world_to_camera"]) for row in (first, second))
        if np.allclose(first_pose, second_pose, atol=1e-7, rtol=0):
            continue
        left, right = times[index:index + 2]
        for fraction in (0.35, 0.65, 0.45, 0.55):
            stamp = left + round((right - left) * fraction)
            if stamp not in excluded:
                break
        else:
            continue
        fraction = (stamp - left) / (right - left)
        pose_pair = np.asarray([first_pose, second_pose])
        orientations = pose_pair[:, :, :3].transpose(0, 2, 1)
        centers = -(orientations @ pose_pair[:, :, 3:])[..., 0]
        rotation = Slerp([0, 1], Rotation.from_matrix(orientations))([fraction]).as_matrix()[0].T
        center = (1 - fraction) * centers[0] + fraction * centers[1]
        intrinsics = (1 - fraction) * np.asarray(first["intrinsics"]) + fraction * np.asarray(second["intrinsics"])
        reference = first if fraction <= .5 else second
        candidates.append({
            "timestamp_ns": stamp, "world_to_camera": np.column_stack([rotation, -rotation @ center]).tolist(),
            "intrinsics": intrinsics.tolist(), "reference": reference["image"],
        })
    if len(candidates) < 2:
        raise ValueError("Need at least two distinct intermediate training poses for Difix refinement")
    indexes = np.linspace(0, len(candidates) - 1, min(count, len(candidates)), dtype=int)
    return [{**candidates[i], "image": f"view_{index:03}.png"} for index, i in enumerate(indexes, start=1)]


def render_pseudo(renderer, pseudo, out):
    raw = out / "pseudo/raw"
    raw.mkdir(parents=True)
    publish_json(out / "pseudo/cameras.json", pseudo)
    for index, row in enumerate(pseudo, start=1):
        renderer.image(row).save(raw / row["image"])
        progress(out, "render", index, len(pseudo))


def make_targets(pseudo, images, out, mode):
    raw, fixed = out / "pseudo/raw", out / "pseudo/repaired"
    fixed.mkdir()
    progress(out, "repair", 0, len(pseudo))
    load_pipeline, fix, soft_mask = repair_tools()
    pipe = load_pipeline()
    for index, row in enumerate(pseudo, start=1):
        with Image.open(raw / row["image"]) as image, Image.open(images / row["reference"]) as source:
            before, guide = image.convert("RGB"), source.convert("RGB")
        after = fix(pipe, before, guide)
        if mode == "selected":
            after = blend_selected(before, after, guide, soft_mask)
        after.save(fixed / row["image"])
        progress(out, "repair", index, len(pseudo))
    return fixed


def progress(out, phase, done, total, **metrics):
    publish_json(out / "progress.json", {"phase": phase, "done": done, "total": total, **metrics})
    print(f"{phase} {done}/{total}", flush=True)


def optimize(renderer, training, pseudo, images, fixed, out, steps):
    cloud = renderer.cloud
    for parameter in (cloud._xyz, cloud._scaling, cloud._rotation):
        parameter.requires_grad_(False)
    optimizer = torch.optim.Adam([
        {"params": [cloud._features_dc], "lr": 0.0005},
        {"params": [cloud._features_rest], "lr": 0.00008},
        {"params": [cloud._opacity], "lr": 0.002},
    ])
    cameras = [renderer.camera(row) for row in training]
    pseudo_views = [renderer.camera(row) for row in pseudo]
    random = np.random.default_rng(42)

    @lru_cache(maxsize=12)
    def pixels(path):
        with Image.open(path) as image:
            return np.array(image.convert("RGB"))

    progress(out, "optimize", 0, steps)
    for step in range(1, steps + 1):
        is_pseudo = step % 3 == 0
        group = pseudo if is_pseudo else training
        index = int(random.integers(len(group)))
        camera = pseudo_views[index] if is_pseudo else cameras[index]
        target_dir = fixed if is_pseudo else images
        target = torch.from_numpy(pixels(target_dir / group[index]["image"])).to(device="cuda", dtype=torch.float32)
        target = target.permute(2, 0, 1).div_(255)
        optimizer.zero_grad(set_to_none=True)
        loss = (renderer.render(camera) - target).abs().mean()
        weight = 0.35 if is_pseudo else 1.0
        (loss * weight).backward()
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == steps:
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError("Non-finite refinement loss")
            progress(out, "optimize", step, steps, loss=value)


def evaluate(renderer, heldout, run, out, base_metrics):
    renders = out / "renders"
    renders.mkdir()
    scores = []
    base = {frame["image"]: frame["psnr_db"] for frame in base_metrics["holdout"]}
    progress(out, "evaluate", 0, len(heldout))
    for index, row in enumerate(heldout, start=1):
        name = row["image"]
        image = renderer.image(row)
        image.save(renders / name)
        with Image.open(run / "holdout/gt" / name) as target:
            mse = np.mean((np.asarray(image, dtype=np.float32) - np.asarray(target.convert("RGB"), dtype=np.float32)) ** 2)
        scores.append({"image": name, "base_psnr_db": base[name],
                       "psnr_db": -10 * math.log10(max(mse / 255**2, 1e-16))})
        progress(out, "evaluate", index, len(heldout))
    return scores


def refinement_inputs(run):
    trajectory = read_json(run / "trajectory.json")["cameras"]
    training = sorted((row for row in trajectory if row["split"] == "train"), key=lambda row: row["timestamp_ns"])
    heldout = [row for row in trajectory if row["split"] == "holdout"]
    if not training or not heldout:
        raise ValueError("Need training cameras and a separate holdout set")
    return training, heldout


def run_phase(run, out, ply, mode, views, steps, phase):
    started = perf_counter()
    images = run / "scene/images"
    if phase == "repair":
        make_targets(read_json(out / "pseudo/cameras.json"), images, out, mode)
        return
    base_model = run / "model"
    config = model_config(base_model / "cfg_args")
    width, height = read_json(run / "inputs.json")["size"]
    training, heldout = refinement_inputs(run)
    renderer = GaussianRenderer(ply, width, height, config, reconstruction_for(run))
    if phase == "render":
        pseudo = read_json(out / "pseudo/cameras.json")
        render_pseudo(renderer, pseudo, out)
        return
    pseudo = read_json(out / "pseudo/cameras.json")
    fixed = out / "pseudo/repaired"
    optimize(renderer, training, pseudo, images, fixed, out, steps)
    scores = evaluate(renderer, heldout, run, out, read_json(run / "metrics.json"))
    destination = out / "model"
    cloud = destination / "point_cloud" / f"iteration_{steps}" / "point_cloud.ply"
    cloud.parent.mkdir(parents=True, exist_ok=True)
    renderer.cloud.save_ply(str(cloud))
    for filename in ("cameras.json", "input.ply", "exposure.json"):
        if (base_model / filename).is_file():
            shutil.copyfile(base_model / filename, destination / filename)
    config["model_path"] = str(destination)
    (destination / "cfg_args").write_text(str(Namespace(**config)) + "\n")
    publish_json(out / "report.json", {
        "mode": mode, "views": len(pseudo), "steps": steps, "wall_s": perf_counter() - started,
        "base_mean_psnr_db": float(np.mean([row["base_psnr_db"] for row in scores])),
        "mean_psnr_db": float(np.mean([row["psnr_db"] for row in scores])),
        "frames": scores, "model": str(cloud.relative_to(out)), "reconstruction": reconstruction_for(run),
    })


def run_refinement(run, out, ply, mode, views, steps):
    """Separate the renderer and diffusion runtimes so each uses its own environment."""
    started = perf_counter()
    backend = RECONSTRUCTORS[reconstruction_for(run)]
    training, heldout = refinement_inputs(run)
    pseudo = pseudo_cameras(training, [row["timestamp_ns"] for row in heldout], views)
    (out / "pseudo").mkdir(exist_ok=True)
    publish_json(out / "pseudo/cameras.json", pseudo)
    args = [str(Path(__file__).resolve()), str(run), str(out), "--base-ply", str(ply),
            "--mode", mode, "--views", str(views), "--steps", str(steps)]
    for phase, python in (("render", backend.python), ("repair", DIFIX_PYTHON), ("optimize", backend.python)):
        subprocess.run([str(python), *args, "--phase", phase], check=True)
    report = read_json(out / "report.json")
    report["wall_s"] = perf_counter() - started
    publish_json(out / "report.json", report)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-ply", type=Path, required=True)
    parser.add_argument("--mode", choices=("full", "selected"), default="selected")
    parser.add_argument("--views", type=int, default=12)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--phase", choices=("render", "repair", "optimize"), help= "Internal worker phase")
    args = parser.parse_args()
    if not 2 <= args.views <= 32 or not 3 <= args.steps <= 3000:
        parser.error("Expected 2–32 pseudo views and 3–3000 optimization steps")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase:
        run_phase(args.run, args.output, args.base_ply, args.mode, args.views, args.steps, args.phase)
    else:
        run_refinement(args.run, args.output, args.base_ply, args.mode, args.views, args.steps)


if __name__ == "__main__":
    main()
