"""Export VGGT cameras and initial points for the FastGS scene loader."""
import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation


def write_sparse_model(prediction, destination, size=(518, 294)):
    with np.load(prediction / "cameras.npz", allow_pickle=False) as cameras:
        names = cameras["names"]
        poses = cameras["w2c"]
        intrinsics = cameras["K"]

    width, height = size
    if not np.isfinite(poses).all() or not np.isfinite(intrinsics).all():
        raise ValueError("VGGT returned non-finite camera parameters")
    if not np.allclose(intrinsics[:, :2, 2], [width / 2, height / 2]):
        raise ValueError("The FastGS camera loader requires centered principal points")
    if np.any(intrinsics[:, (0, 1), (0, 1)] <= 0):
        raise ValueError("VGGT returned non-positive focal lengths")

    quaternions = Rotation.from_matrix(poses[:, :, :3]).as_quat()[:, [3, 0, 1, 2]]
    with (destination / "cameras.txt").open("w") as camera_file, (
        destination / "images.txt"
    ).open("w") as image_file:
        for camera_id, (name, intrinsic, pose, quaternion) in enumerate(
            zip(names, intrinsics, poses, quaternions, strict=True), start=1
        ):
            fx, fy = intrinsic[0, 0], intrinsic[1, 1]
            cx, cy = intrinsic[:2, 2]
            camera_file.write(f"{camera_id} PINHOLE {width} {height} {fx} {fy} {cx} {cy}\n")
            pose_values = " ".join(format(value, ".16g") for value in (*quaternion, *pose[:, 3]))
            # The blank line represents an empty list of 2D feature observations.
            image_file.write(f"{camera_id} {pose_values} {camera_id} {name}\n\n")

    points = PlyData.read(prediction / "points.ply")["vertex"].data
    if len(points) == 0:
        raise ValueError("VGGT returned an empty initialization cloud")
    normals = [(field, "f4") for field in ("nx", "ny", "nz")]
    vertices = np.zeros(len(points), dtype=points.dtype.descr + normals)
    for name in points.dtype.names:
        vertices[name] = points[name]
    PlyData([PlyElement.describe(vertices, "vertex")]).write(destination / "points3D.ply")
