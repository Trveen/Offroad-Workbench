"""VGGT + FastGS with timestamped inputs and leakage-free held-out rendering."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from reconstruction_progress import publish_initialization
from workbench_config import FASTGS_REPO as FASTGS, FASTGS_PYTHON, VGGT_PYTHON, VGGT_WEIGHTS

ROOT = Path(__file__).resolve().parent
VGGT_LONG_EDGE = 518
VGGT_PIXEL_BUDGET = 518 * 294
VGGT_PATCH = 14
ACCEPTANCE_IMAGE_SIZE = (518, 294)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def image_sizes(source, long_edge):
    width, height = source
    render_scale = min(1, long_edge / max(source))
    proxy_scale = min(render_scale, VGGT_LONG_EDGE / max(source), math.sqrt(VGGT_PIXEL_BUDGET / (width * height)))
    render = tuple(max(1, round(side * render_scale)) for side in source)
    proxy = tuple(VGGT_PATCH * max(1, round(side * proxy_scale / VGGT_PATCH)) for side in source)
    return render, proxy


def prepare(args, run):
    from PIL import Image

    acceptance = getattr(args, "acceptance_20261201", False)
    resample = Image.Resampling.BICUBIC if acceptance else Image.Resampling.LANCZOS
    with args.timestamps.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"filename", "timestamp_ns"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV requires filename,timestamp_ns columns")
        frames = sorted(reader, key=lambda row: int(row["timestamp_ns"]))
    timestamps = [int(row["timestamp_ns"]) for row in frames]
    if len(timestamps) != len(set(timestamps)) or len(frames) != len({row["filename"] for row in frames}):
        raise ValueError("Frame paths and timestamps must both be unique")
    root = args.images.resolve(strict=True)
    train, held = [], []
    calibration = None
    if args.calibration:
        import yaml
        calibration = yaml.safe_load(args.calibration.read_text())
        if not isinstance(calibration, dict):
            raise ValueError("Expected a camera calibration mapping")
    image_shape = None
    rectify = None
    proxy_dir = run / "inputs"
    image_dirs = {"train": run / "scene/images", "holdout": run / "holdout/gt"}
    for folder in image_dirs.values():
        folder.mkdir(parents=True)
    for index, row in enumerate(frames):
        source = (root / row["filename"]).resolve(strict=True)
        if not source.is_relative_to(root) or not source.is_file():
            raise ValueError(f"Invalid input image: {source}")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if row.get("sha256") and row["sha256"] != digest:
            raise ValueError(f"Image checksum mismatch: {source}")
        name = f"frame_{index:06}.png"
        is_held = (index + 1) % args.holdout_every == 0 and index < len(frames) - 1
        split = "holdout" if is_held else "train"
        with Image.open(source) as original:
            image = original.convert("RGB")
        if image_shape is None:
            image_shape = image.size
            if acceptance:
                render_size = vggt_size = ACCEPTANCE_IMAGE_SIZE
            else:
                render_size, vggt_size = image_sizes(image_shape, getattr(args, "long_edge", VGGT_LONG_EDGE))
            if render_size == vggt_size:
                proxy_dir.symlink_to("scene/images", target_is_directory=True)
            else:
                proxy_dir.mkdir()
            if calibration is not None:
                rectify = make_rectifier(calibration, image_shape)
        if image.size != image_shape:
            raise ValueError(f"Mixed image dimensions: {source}")
        if rectify is not None:
            image = rectify(image)
        image.resize(render_size, resample).save(image_dirs[split] / name)
        if split == "train" and render_size != vggt_size:
            image.resize(vggt_size, Image.Resampling.LANCZOS).save(proxy_dir / name)
        record = {
            "image": name, "source": str(source), "timestamp_ns": timestamps[index],
            "time_s": (timestamps[index] - timestamps[0]) / 1e9,
            "sha256": digest, "split": split,
        }
        (held if is_held else train).append(record)
    if len(train) < 10 or not held:
        raise ValueError("FastGS needs at least 10 training frames and evaluation needs at least one held-out frame")
    print(f"Input {image_shape[0]}x{image_shape[1]} | VGGT {vggt_size[0]}x{vggt_size[1]} | "
          f"FastGS and held-out renders {render_size[0]}x{render_size[1]}", flush=True)
    write_json(run / "inputs.json", {
        "source_size": image_shape, "size": render_size, "vggt_size": vggt_size, "records": train,
    })
    write_json(run / "holdout.json", {"size": render_size, "records": held, "pose_source": "train-only timestamp interpolation"})
    if calibration is not None:
        write_json(run / "calibration.json", calibration)
    return len(train), len(held)


def make_rectifier(calibration, size):
    import cv2
    import numpy as np
    from PIL import Image

    expected = calibration.get("resolution") or [calibration.get("image_width"), calibration.get("image_height")]
    if list(size) != list(expected):
        raise ValueError(f"Calibration size {expected} differs from the images {size}")
    def values(*keys):
        value = next((calibration[key] for key in keys if key in calibration), None)
        return value.get("data") if isinstance(value, dict) else value

    matrix = np.asarray(values("camera_matrix", "k"), dtype=np.float64).reshape(3, 3)
    distortion = np.asarray(values("distortion_coefficients", "dist_coeffs", "d"), dtype=np.float64).reshape(-1)
    if not np.isfinite(matrix).all() or not np.isfinite(distortion).all() or min(matrix[0, 0], matrix[1, 1]) <= 0:
        raise ValueError("Invalid calibration parameters")
    model = calibration.get("distortion_model", "equidistant" if calibration.get("fisheye") else "plumb_bob")
    if not distortion.size:
        return lambda image: image
    if model == "equidistant":
        centered = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(matrix, distortion, size, np.eye(3))
        centered[:2, 2] = np.asarray(size) / 2
        maps = cv2.fisheye.initUndistortRectifyMap(matrix, distortion, np.eye(3), centered, size, cv2.CV_32FC1)
    elif model in {"plumb_bob", "rational_polynomial", ""}:
        centered, _ = cv2.getOptimalNewCameraMatrix(matrix, distortion, size, 0, size, centerPrincipalPoint=True)
        maps = cv2.initUndistortRectifyMap(matrix, distortion, None, centered, size, cv2.CV_32FC1)
    else:
        raise ValueError(f"Unsupported distortion model: {model}")
    return lambda image: Image.fromarray(cv2.remap(np.asarray(image), *maps, interpolation=cv2.INTER_LINEAR))


def geometry(run):
    import numpy as np

    import vggt_run
    from prepare_scene import write_sparse_model

    manifest = json.loads((run / "inputs.json").read_text())
    count = len(manifest["records"])
    render_size = manifest["size"]
    vggt_size = manifest.get("vggt_size", render_size)
    window = min(count, 32)
    vggt_run.ROOT = run
    vggt_run.run("init", window=window, overlap=window // 2, use_loop=False)
    prediction = run / "vggt/init"
    if render_size != vggt_size:
        camera_file = prediction / "cameras.npz"
        with np.load(camera_file, allow_pickle=False) as camera_data:
            values = {key: camera_data[key] for key in camera_data.files}
        intrinsics = values["K"]
        scales = np.asarray(render_size, dtype=intrinsics.dtype) / vggt_size
        values["K"] = intrinsics.copy()
        values["K"][:, :2, :] *= scales[:, None]
        np.savez(camera_file, **values, K_vggt=intrinsics)
    sparse = run / "scene/sparse/0"
    sparse.mkdir(parents=True)
    write_sparse_model(prediction, sparse, size=render_size)


def evaluate(run, iteration):
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy.spatial.transform import Rotation, Slerp
    import torch
    from argparse import ArgumentParser

    sys.path.insert(0, str(FASTGS))
    from arguments import PipelineParams, OptimizationParams
    from gaussian_renderer import GaussianModel, render_fastgs
    from scene.cameras import MiniCam
    from utils.graphics_utils import getProjectionMatrix

    manifest = json.loads((run / "inputs.json").read_text())
    training = manifest["records"]
    width, height = manifest["size"]
    held = json.loads((run / "holdout.json").read_text())["records"]
    with np.load(run / "vggt/init/cameras.npz", allow_pickle=False) as data:
        if list(data["names"]) != [x["image"] for x in training]:
            raise ValueError("VGGT camera order differs from the training manifest")
        world_to_camera = data["w2c"]
        intrinsics = data["K"]
    times = [row["time_s"] for row in training]
    test_times = [row["time_s"] for row in held]
    camera_to_world = world_to_camera[:, :, :3].transpose(0, 2, 1)
    centers = -(camera_to_world @ world_to_camera[:, :, 3:])[..., 0]
    held_rotations = Slerp(times, Rotation.from_matrix(camera_to_world))(test_times).as_matrix()
    held_centers = np.stack([np.interp(test_times, times, centers[:, axis]) for axis in range(3)], axis=1)
    focal = intrinsics[:, (0, 1), (0, 1)]
    held_focal = np.stack([np.interp(test_times, times, focal[:, axis]) for axis in range(2)], axis=1)
    trajectory = []
    for rows, rotations, positions, lengths in (
        (training, camera_to_world, centers, focal), (held, held_rotations, held_centers, held_focal),
    ):
        for row, rotation, position, length in zip(rows, rotations, positions, lengths, strict=True):
            r = rotation.T
            trajectory.append({
                "image": row["image"], "timestamp_ns": row["timestamp_ns"], "split": row["split"],
                "center": position.tolist(), "world_to_camera": np.column_stack([r, -r @ position]).tolist(),
                "intrinsics": [[float(length[0]), 0, width / 2], [0, float(length[1]), height / 2], [0, 0, 1]],
                "pose_source": "vggt" if row["split"] == "train" else "train-only timestamp interpolation",
            })
    trajectory.sort(key=lambda x: x["timestamp_ns"])
    write_json(run / "trajectory.json", {"scale": "VGGT arbitrary units", "cameras": trajectory})
    with (run / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "timestamp_ns", "split", "x", "y", "z"])
        writer.writerows([c["image"], c["timestamp_ns"], c["split"], *c["center"]] for c in trajectory)

    cloud = run / "model/point_cloud" / f"iteration_{iteration}/point_cloud.ply"
    model = GaussianModel(3, optimizer_type="default")
    model.load_ply(str(cloud))
    if not len(model.get_xyz) or not torch.isfinite(model.get_xyz).all():
        raise ValueError("Invalid or empty final Gaussian model")
    parser = ArgumentParser(add_help=False)
    options, params = OptimizationParams(parser), PipelineParams(parser)
    parsed = parser.parse_args([])
    background = torch.zeros(3, device="cuda")
    out = run / "holdout/renders"
    out.mkdir()
    scores = []
    samples = set(np.linspace(0, len(held) - 1, min(len(held), 5), dtype=int))
    preview = Image.new("RGB", (width * 2, (height + 25) * len(samples)), "#141821")
    draw = ImageDraw.Draw(preview)
    for index, row in enumerate([c for c in trajectory if c["split"] == "holdout"]):
        view = np.eye(4, dtype=np.float32)
        view[:3, :] = row["world_to_camera"]
        transform = torch.as_tensor(view, device="cuda").T.contiguous()
        fx, fy = row["intrinsics"][0][0], row["intrinsics"][1][1]
        fovx, fovy = 2 * math.atan(width / (2 * fx)), 2 * math.atan(height / (2 * fy))
        projection = getProjectionMatrix(0.01, 100.0, fovx, fovy).T.cuda()
        camera = MiniCam(width, height, fovy, fovx, 0.01, 100.0, transform, transform @ projection)
        with torch.no_grad():
            rgb = render_fastgs(camera, model, params.extract(parsed), background, options.extract(parsed).mult)["render"]
            array = (rgb.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        prediction = Image.fromarray(array)
        prediction.save(out / row["image"])
        with Image.open(run / "holdout/gt" / row["image"]) as target:
            mse = np.mean((array.astype(np.float64) - np.asarray(target)) ** 2) / 255**2
            scores.append({"image": row["image"], "psnr_db": -10 * math.log10(max(mse, 1e-16))})
            if index in samples:
                y = sum(i < index for i in samples) * (height + 25)
                draw.text((9, y + 6), f"REFERENCE  {row['image']}", fill="white")
                draw.text((width + 9, y + 6), f"INTERPOLATED VIEW   {scores[-1]['psnr_db']:.2f} dB", fill="white")
                preview.paste(target, (0, y + 25))
                preview.paste(prediction, (width, y + 25))
    preview.save(run / "preview.jpg", quality=91)
    write_json(run / "metrics.json", {
        "training_frames": len(training), "heldout_frames": len(held), "final_gaussians": len(model.get_xyz),
        "holdout_mean_psnr_db": float(np.mean([score["psnr_db"] for score in scores])), "holdout": scores,
        "image_size": [width, height],
        "pose_source": "train-only timestamp interpolation; PSNR includes pose interpolation error",
    })


def run_pipeline(args):
    if args.holdout_every < 2 or args.iterations < 1:
        raise ValueError("Expected --holdout-every >= 2 and --iterations >= 1")
    for setting, path in (
        ("WORKBENCH_VGGT_PYTHON", VGGT_PYTHON),
        ("WORKBENCH_VGGT_WEIGHTS", VGGT_WEIGHTS),
        ("WORKBENCH_FASTGS_PYTHON", FASTGS_PYTHON),
        ("WORKBENCH_FASTGS_REPO", FASTGS / "render.py"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{setting}: {path}. See SETUP.md.")
    run = args.output.resolve()
    run.mkdir(parents=True)
    start = perf_counter()
    wall = {}
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    def stage(name, command, cwd=ROOT):
        started = perf_counter()
        print(f"{name}: {run / (name + '.log')}", flush=True)
        with (run / (name + ".log")).open("w") as log:
            subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        wall[name] = perf_counter() - started
    train, held = prepare(args, run)
    wall["prepare"] = perf_counter() - start
    geometry_command = [VGGT_PYTHON, __file__, "_geometry", run]
    if args.live_preview:
        geometry_command.append("--live-preview")
    stage("vggt", geometry_command)
    model = run / "model"
    command = [FASTGS_PYTHON, ROOT / "train_fastgs.py", "-s", run / "scene", "-m", model,
               "--iterations", str(args.iterations)]
    if args.live_preview:
        command += ["--preview-dir", run / "progress"]
    stage("train", command, FASTGS)
    stage("render", [FASTGS_PYTHON, FASTGS / "render.py", "-m", model, "--iteration", str(args.iterations), "--skip_test"], FASTGS)
    for name in ("renders", "gt"):
        if len(list((model / f"train/ours_{args.iterations}" / name).glob("*.png"))) != train:
            raise RuntimeError(f"Incomplete training preview export: {name}")
    stage("evaluate", [FASTGS_PYTHON, __file__, "_evaluate", run, str(args.iterations)], FASTGS)
    wall["total"] = perf_counter() - start
    write_json(run / "timings.json", wall)
    print(f"Complete: {train} train, {held} held-out frames; {run}", flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_geometry":
        run = Path(sys.argv[2])
        geometry(run)
        if "--live-preview" in sys.argv[3:]:
            try:
                size = json.loads((run / "inputs.json").read_text())["size"]
                publish_initialization(run, run / "vggt/init", size)
            except (OSError, ValueError, KeyError) as error:
                print(f"Initialization preview unavailable: {error}", file=sys.stderr, flush=True)
        return
    if len(sys.argv) > 1 and sys.argv[1] == "_evaluate":
        evaluate(Path(sys.argv[2]), int(sys.argv[3]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--timestamps", type=Path, required=True, help="CSV: filename,timestamp_ns[,sha256]")
    parser.add_argument("--output", type=Path, required=True, help="A new output directory")
    parser.add_argument("--calibration", type=Path, help="OpenCV/ROS camera calibration in JSON or YAML")
    parser.add_argument("--holdout-every", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30_000)
    parser.add_argument("--long-edge", type=int, choices=(518, 896, 1280), default=VGGT_LONG_EDGE,
                        help="Maximum longer edge for FastGS and output renders")
    parser.add_argument("--acceptance-20261201", action="store_true",
                        help="Use the original 518x294 bicubic image preprocessing")
    parser.add_argument("--live-preview", action="store_true", help="Export actual reconstruction previews")
    args = parser.parse_args()
    if args.acceptance_20261201 and args.long_edge != VGGT_LONG_EDGE:
        parser.error("--acceptance-20261201 requires --long-edge 518")
    run_pipeline(args)


if __name__ == "__main__":
    main()
