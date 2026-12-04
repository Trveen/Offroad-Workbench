"""Publish real reconstruction previews for the workstation."""
import json
import math
from pathlib import Path
from time import perf_counter


def publish_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def publish_image(path, image):
    temporary = path.with_suffix(".tmp")
    image.save(temporary, format="JPEG", quality=86)
    temporary.replace(path)


def publish_initialization(run, prediction, size):
    import numpy as np
    from PIL import Image
    from plyfile import PlyData

    with np.load(prediction / "cameras.npz", allow_pickle=False) as cameras:
        names = cameras["names"]
        poses = cameras["w2c"]
        intrinsics = cameras["K"]
    index = len(names) // 2
    points = PlyData.read(prediction / "points.ply")["vertex"].data
    xyz = np.column_stack([points[key] for key in ("x", "y", "z")])
    rgb = np.column_stack([points[key] for key in ("red", "green", "blue")])
    camera_points = xyz @ poses[index, :, :3].T + poses[index, :, 3]
    positive = np.isfinite(camera_points).all(axis=1) & (camera_points[:, 2] > 0.001)
    depth = camera_points[positive, 2]
    pixels = (camera_points[positive] @ intrinsics[index].T)[:, :2] / depth[:, None]
    width, height = size
    visible = ((pixels[:, 0] >= 0) & (pixels[:, 0] < width)
               & (pixels[:, 1] >= 0) & (pixels[:, 1] < height))
    x, y = pixels[visible].astype(np.int64).T
    locations = y * width + x
    nearest = np.argsort(depth[visible])
    _, unique = np.unique(locations[nearest], return_index=True)
    color = np.empty((height * width, 3), dtype=np.uint8)
    color[:] = (16, 21, 24)
    at = nearest[unique]
    color[locations[at]] = rgb[positive][visible][at]
    progress = run / "progress"
    progress.mkdir(exist_ok=True)
    publish_image(progress / "initial.jpg", Image.fromarray(color.reshape(height, width, 3)))
    centers = -(poses[:, :, :3].transpose(0, 2, 1) @ poses[:, :, 3:])[..., 0]
    publish_json(progress / "initial.json", {
        "camera": str(names[index]), "point_count": len(points),
        "cameras": [{"image": str(name), "split": "train", "center": center.tolist()}
                    for name, center in zip(names, centers)],
    })


class TrainingPreview:
    def __init__(self, directory, total, render):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.total = total
        self.interval = math.ceil(total / 24)
        self.render = render
        self.started = perf_counter()
        self.frames = []
        self.camera = None
        self.disabled = False

    def __call__(self, iteration, scene, pipeline, background, multiplier):
        if self.disabled or (iteration not in {1, self.total} and iteration % self.interval):
            return
        try:
            self.capture(iteration, scene, pipeline, background, multiplier)
        except (OSError, RuntimeError, ValueError) as error:
            self.disabled = True
            print(f"Training preview disabled: {error}", flush=True)

    def capture(self, iteration, scene, pipeline, background, multiplier):
        from PIL import Image
        import torch

        if self.camera is None:
            cameras = sorted(scene.getTrainCameras(), key=lambda camera: camera.image_name)
            self.camera = cameras[len(cameras) // 2]
        with torch.no_grad():
            rgb = self.render(self.camera, scene.gaussians, pipeline, background, multiplier)["render"]
            pixels = rgb.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
        image = Image.fromarray(pixels)
        image.thumbnail((640, 640), Image.Resampling.LANCZOS)
        filename = f"train_{iteration:06}.jpg"
        publish_image(self.directory / filename, image)
        self.frames.append({
            "iteration": iteration, "image": filename, "gaussians": len(scene.gaussians.get_xyz),
            "elapsed_s": round(perf_counter() - self.started, 1),
        })
        publish_json(self.directory / "training.json", {
            "camera": Path(self.camera.image_name).with_suffix(".png").name,
            "total": self.total, "frames": self.frames,
        })
