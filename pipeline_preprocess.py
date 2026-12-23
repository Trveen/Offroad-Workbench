"""Image preparation and replaceable geometry initializers."""
import csv
import hashlib
import json
import math
import sys
from time import perf_counter

from reconstruction_progress import publish_initialization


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
                if getattr(args, "preprocessing", "vggt") == "colmap":
                    vggt_size = render_size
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
        raise ValueError("Reconstruction needs at least 10 training frames and evaluation needs at least one held-out frame")
    print(f"Input {image_shape[0]}x{image_shape[1]} | Initialization {vggt_size[0]}x{vggt_size[1]} | "
          f"Training and held-out renders {render_size[0]}x{render_size[1]}", flush=True)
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


def geometry_vggt(run):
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
    return prediction


def colmap_attempt(pc, directory, images, names, size, mode, guided=False):
    """Run a complete COLMAP attempt with its own feature database."""
    directory.mkdir(parents=True, exist_ok=True)
    database = str(directory / "database.db")
    sparse = directory / "sparse"
    sparse.mkdir()
    threads = 8
    extraction = pc.FeatureExtractionOptions(num_threads=threads, max_image_size=max(size), use_gpu=False)
    matching = pc.FeatureMatchingOptions(num_threads=threads, use_gpu=False, guided_matching=guided)
    options = pc.IncrementalPipelineOptions(num_threads=threads, ba_use_gpu=False, random_seed=42,
                                            ba_refine_principal_point=False)
    options.mapper.num_threads = threads
    if guided:
        extraction.sift.max_num_features = 16000
        extraction.sift.peak_threshold = 0.003
        extraction.sift.domain_size_pooling = True
        matching.sift.max_ratio = 0.85
        options.mapper.init_min_tri_angle = 8.0
        options.mapper.max_reg_trials = 6
    profile = "guided" if guided else "standard"
    print(f"COLMAP {profile} feature extraction", flush=True)
    pc.extract_features(database, images, image_names=names, camera_mode=pc.CameraMode.SINGLE,
                        camera_model="PINHOLE", extraction_options=extraction, device=pc.Device.cpu)
    print(f"COLMAP {profile} {mode} matching", flush=True)
    if mode == "exhaustive":
        pc.match_exhaustive(database, matching_options=matching, device=pc.Device.cpu)
    else:
        pairing = pc.SequentialPairingOptions(overlap=15, quadratic_overlap=True)
        pc.match_sequential(database, matching_options=matching, pairing_options=pairing, device=pc.Device.cpu)
    print(f"COLMAP {profile} incremental mapping", flush=True)
    models = pc.incremental_mapping(database, images, str(sparse), options=options)
    best = max(models.values(), key=lambda model: (model.num_reg_images(), model.num_points3D()), default=None)
    registered = {image.name: image for image in best.images.values() if image.has_pose} if best else {}
    stats = {"profile": profile, "registered": len(registered), "input_views": len(names),
             "missing": sorted(set(names) - set(registered)), "points": best.num_points3D() if best else 0,
             "reprojection_error_px": best.compute_mean_reprojection_error() if best and best.num_points3D() else None}
    print(f"COLMAP {profile}: registered {len(registered)}/{len(names)} training views", flush=True)
    return best, registered, stats


def geometry_colmap(run, matching="auto"):
    """Estimate a centered pinhole model, retrying incomplete registrations with guided matching."""
    import numpy as np
    import pycolmap as pc
    from plyfile import PlyData, PlyElement
    from prepare_scene import write_sparse_model

    manifest = json.loads((run / "inputs.json").read_text())
    names = [row["image"] for row in manifest["records"]]
    width, height = manifest["size"]
    prediction = run / "colmap/init"
    prediction.mkdir(parents=True)
    images = str(run / "scene/images")
    mode = "exhaustive" if matching == "auto" and len(names) <= 60 else matching
    if mode == "auto":
        mode = "sequential"
    start = perf_counter()
    attempts = []
    best, registered, stats = colmap_attempt(pc, prediction, images, names, (width, height), mode)
    attempts.append(stats)
    write_json(prediction / "attempts.json", {"attempts": attempts})
    if stats["missing"] or not stats["points"]:
        print("COLMAP standard registration is incomplete; retrying with denser SIFT features and guided matching.", flush=True)
        best, registered, stats = colmap_attempt(pc, prediction / "retry-guided", images, names, (width, height), mode, guided=True)
        attempts.append(stats)
        write_json(prediction / "attempts.json", {"attempts": attempts})
    if stats["missing"] or not stats["points"]:
        best_attempt = max(attempts, key=lambda item: item["registered"])
        count = best_attempt["registered"]
        raise RuntimeError(f"COLMAP 相机注册不足：稳健重试后最多 {count}/{len(names)} 张训练图像成功注册。"
                           "请提高视频采样帧率（例如 3 FPS）、增加相邻画面重叠，或选择 VGGT 初始化。"
                           f"未注册文件：{', '.join(best_attempt['missing'])}")
    views = [registered[name] for name in names]
    poses = np.stack([image.cam_from_world().matrix() for image in views])
    intrinsics = np.stack([image.camera.calibration_matrix() for image in views])
    points = list(best.points3D.values())
    if not points:
        raise RuntimeError("COLMAP did not triangulate any points.")
    np.savez(prediction / "cameras.npz", names=names, w2c=poses, K=intrinsics)
    vertices = np.empty(len(points), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                                             ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    xyz = np.stack([point.xyz for point in points])
    colors = np.stack([point.color for point in points])
    for column, name in enumerate(("x", "y", "z")):
        vertices[name] = xyz[:, column]
    for column, name in enumerate(("red", "green", "blue")):
        vertices[name] = colors[:, column]
    PlyData([PlyElement.describe(vertices, "vertex")]).write(prediction / "points.ply")
    destination = run / "scene/sparse/0"
    destination.mkdir(parents=True)
    write_sparse_model(prediction, destination, size=(width, height))
    write_json(prediction / "metrics.json", {"registered": len(names), "input_views": len(names), "points": len(points),
               "reprojection_error_px": best.compute_mean_reprojection_error(), "profile": stats["profile"],
               "attempts": attempts, "matching": mode, "total_s": perf_counter() - start})
    print(f"COLMAP registered {len(names)} views; {len(points)} initial points", flush=True)
    return prediction


def geometry(run, algorithm="vggt", matching="auto", preview=False):
    if algorithm == "vggt":
        prediction = geometry_vggt(run)
    elif algorithm == "colmap":
        prediction = geometry_colmap(run, matching)
    else:
        raise ValueError(f"Unsupported preprocessing algorithm: {algorithm}")
    if preview:
        try:
            size = json.loads((run / "inputs.json").read_text())["size"]
            publish_initialization(run, prediction, size)
        except (OSError, ValueError, KeyError) as error:
            print(f"Initialization preview unavailable: {error}", file=sys.stderr, flush=True)
    return prediction


def geometry_path(run, algorithm):
    return run / algorithm / "init"
