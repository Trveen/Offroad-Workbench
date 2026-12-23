"""Reconstruction adapters, shared held-out evaluation, and SDS-GS preparation."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from pipeline_algorithms import RECONSTRUCTORS
from pipeline_preprocess import geometry_path, write_json
from workbench_config import SDS_MAP, SDS_WEIGHTS

ROOT = Path(__file__).resolve().parent
TRAINERS = {"fastgs": "train_fastgs.py", "3dgs": "train_3dgs.py", "sds-gs": "train_sds.py"}


def prepare_sds_heatmaps(run):
    """Run the existing MambaVision script in an isolated directory."""
    from PIL import Image

    manifest = json.loads((run / "inputs.json").read_text())
    image_dir = run / "scene/images"
    target = run / "scene/heatmap_new"
    target.mkdir()
    with TemporaryDirectory(prefix="mambavision-", dir=run) as temporary:
        root = Path(temporary)
        cwd = root / "MambaVision"
        input_link = root / "dataset/360_v2/room/images"
        output_link = cwd / "room/map_1"
        input_link.parent.mkdir(parents=True)
        output_link.parent.mkdir(parents=True)
        input_link.symlink_to(image_dir, target_is_directory=True)
        output_link.symlink_to(target, target_is_directory=True)
        (cwd / "mambavision_tiny_1k.pth.tar").symlink_to(SDS_WEIGHTS.resolve(strict=True))
        subprocess.run([sys.executable, str(SDS_MAP.resolve(strict=True))], cwd=cwd, check=True)
    for record in manifest["records"]:
        heatmap = target / f"{Path(record['image']).stem}_heatmap_gray.png"
        with Image.open(heatmap) as image:
            if image.mode != "L" or list(image.size) != manifest["size"]:
                raise ValueError(f"Invalid SDS-GS heatmap: {heatmap}")
            image.verify()
    print(f"Generated and verified {len(manifest['records'])} training heatmaps", flush=True)


def reconstruct(run, algorithm, iterations, preview, stage):
    backend = RECONSTRUCTORS[algorithm]
    model = run / "model"
    if algorithm == "sds-gs":
        stage("heatmaps", [backend.python, ROOT / "offline_fastgs.py", "_heatmaps", run])
    command = [backend.python, ROOT / TRAINERS[algorithm], "-s", run / "scene", "-m", model,
               "--iterations", str(iterations)]
    if preview:
        command += ["--preview-dir", run / "progress"]
    stage("train", command, backend.repository)
    stage("render", [backend.python, backend.repository / "render.py", "-m", model,
                     "--iteration", str(iterations), "--skip_test"], backend.repository)
    expected = len(json.loads((run / "inputs.json").read_text())["records"])
    for name in ("renders", "gt"):
        count = len(list((model / f"train/ours_{iterations}" / name).glob("*.png")))
        if count != expected:
            raise RuntimeError(f"Incomplete training preview export: {name}: {count}/{expected}")
    if not (model / "point_cloud" / f"iteration_{iterations}/point_cloud.ply").is_file():
        raise RuntimeError("Training did not export its final model.")
    return backend


def build_trajectory(run, preprocessing="vggt"):
    import numpy as np
    from scipy.spatial.transform import Rotation, Slerp

    manifest = json.loads((run / "inputs.json").read_text())
    training = manifest["records"]
    width, height = manifest["size"]
    held = json.loads((run / "holdout.json").read_text())["records"]
    with np.load(geometry_path(run, preprocessing) / "cameras.npz", allow_pickle=False) as data:
        if list(data["names"]) != [x["image"] for x in training]:
            raise ValueError("Camera order differs from the training manifest")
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
            trajectory.append({"image": row["image"], "timestamp_ns": row["timestamp_ns"], "split": row["split"],
                "center": position.tolist(), "world_to_camera": np.column_stack([r, -r @ position]).tolist(),
                "intrinsics": [[float(length[0]), 0, width / 2], [0, float(length[1]), height / 2], [0, 0, 1]],
                "pose_source": preprocessing if row["split"] == "train" else "train-only timestamp interpolation"})
    trajectory.sort(key=lambda row: row["timestamp_ns"])
    write_json(run / "trajectory.json", {"scale": f"{preprocessing.upper()} arbitrary units", "cameras": trajectory})
    with (run / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "timestamp_ns", "split", "x", "y", "z"])
        writer.writerows([c["image"], c["timestamp_ns"], c["split"], *c["center"]] for c in trajectory)

    return trajectory


def evaluate(run, iteration, preprocessing="vggt", reconstruction="fastgs"):
    import numpy as np
    from PIL import Image, ImageDraw
    from gaussian_backend import GaussianRenderer, model_config

    manifest = json.loads((run / "inputs.json").read_text())
    training = manifest["records"]
    width, height = manifest["size"]
    held = json.loads((run / "holdout.json").read_text())["records"]
    path = run / "trajectory.json"
    trajectory = json.loads(path.read_text())["cameras"] if path.is_file() else build_trajectory(run, preprocessing)
    model = run / "model"
    cloud = model / "point_cloud" / f"iteration_{iteration}/point_cloud.ply"
    renderer = GaussianRenderer(cloud, width, height, model_config(model / "cfg_args"), reconstruction)
    out = run / "holdout/renders"
    out.mkdir()
    scores = []
    samples = set(np.linspace(0, len(held) - 1, min(len(held), 5), dtype=int))
    preview = Image.new("RGB", (width * 2, (height + 25) * len(samples)), "#141821")
    draw = ImageDraw.Draw(preview)
    for index, row in enumerate(c for c in trajectory if c["split"] == "holdout"):
        prediction = renderer.image(row)
        prediction.save(out / row["image"])
        with Image.open(run / "holdout/gt" / row["image"]) as target:
            mse = np.mean((np.asarray(prediction, dtype=np.float64) - np.asarray(target)) ** 2) / 255**2
            scores.append({"image": row["image"], "psnr_db": -10 * math.log10(max(mse, 1e-16))})
            if index in samples:
                y = sum(i < index for i in samples) * (height + 25)
                draw.text((9, y + 6), f"REFERENCE  {row['image']}", fill="white")
                draw.text((width + 9, y + 6), f"INTERPOLATED VIEW   {scores[-1]['psnr_db']:.2f} dB", fill="white")
                preview.paste(target, (0, y + 25))
                preview.paste(prediction, (width, y + 25))
    preview.save(run / "preview.jpg", quality=91)
    write_json(run / "metrics.json", {
        "training_frames": len(training), "heldout_frames": len(held), "final_gaussians": len(renderer.cloud.get_xyz),
        "holdout_mean_psnr_db": float(np.mean([score["psnr_db"] for score in scores])), "holdout": scores,
        "image_size": [width, height], "preprocessing": preprocessing, "reconstruction": reconstruction,
        "pose_source": "train-only timestamp interpolation; PSNR includes pose interpolation error",
    })
