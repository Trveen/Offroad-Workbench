"""Reconstruct and merge overlapping VGGT-1B geometry windows with no SfM poses."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import torch

from workbench_config import VGGT_REPO, VGGT_WEIGHTS

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(VGGT_REPO))

from vggt.models.vggt import VGGT
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def save_cloud(path, xyz, rgb):
    vertices = np.empty(len(xyz), dtype=[
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
    ])
    for index, key in enumerate(('x', 'y', 'z')):
        vertices[key] = xyz[:, index]
    for index, key in enumerate(('red', 'green', 'blue')):
        vertices[key] = rgb[:, index]
    PlyData([PlyElement.describe(vertices, 'vertex')]).write(path)


def rotations_average(matrices):
    u, _, vt = np.linalg.svd(matrices.mean(axis=0))
    fix = np.diag([1, 1, np.linalg.det(u @ vt)])
    return u @ fix @ vt


def overlap_transform(local, anchor, camera_reference, depth_reference):
    # Window predictions for identical RGB pixels provide depth-scale ratios.
    mask = (local['conf'] >= 1) & (depth_reference['conf'] >= 1)
    mask &= np.isfinite(depth_reference['depth']) & np.isfinite(local['depth'])
    mask &= (depth_reference['depth'] > 0) & (local['depth'] > 0)
    ratio = np.where(mask, depth_reference['depth'] / np.maximum(local['depth'], 1e-8), np.nan)
    scale = float(np.exp(np.nanmedian(np.nanmedian(np.log(ratio), axis=1))))
    assert np.isfinite(scale) and scale > 0
    rotation = rotations_average(camera_reference['rotation'] @ local['rotation'].transpose(0, 2, 1))
    offsets = camera_reference['center'] - scale * (local['center'] @ rotation.T)
    shift = np.median(offsets, axis=0)
    predicted = scale * local['center'] @ rotation.T + shift
    return scale, rotation, shift, {
        'start_frame': anchor + 1, 'scale': scale,
        'median_shared_camera_residual': float(np.median(np.linalg.norm(predicted - camera_reference['center'], axis=1))),
    }


def load_model():
    model = VGGT()
    model.load_state_dict(torch.load(VGGT_WEIGHTS, map_location='cpu', weights_only=True))
    model.track_head = None
    model.point_head = None
    return model.eval().cuda().requires_grad_(False)


def predict(model, filenames):
    with_pixels = []
    for name in filenames:
        with Image.open(ROOT / 'inputs' / name) as img:
            with_pixels.append(np.array(img.convert('RGB')))
    rgb = np.stack(with_pixels)
    images = torch.from_numpy(rgb).cuda().permute(0, 3, 1, 2).float().div_(255)
    torch.cuda.synchronize()
    read = perf_counter()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        result = model(images)
    torch.cuda.synchronize()
    forward = perf_counter()
    extr, k = pose_encoding_to_extri_intri(result['pose_enc'], rgb.shape[1:3])
    extr, k = extr[0].cpu().numpy(), k[0].cpu().numpy()
    depth = result['depth'][0].cpu().numpy()
    conf = result['depth_conf'][0].cpu().numpy()
    return rgb, extr, k, depth, conf, read, forward


def voxel_merge(xyz, rgb, extent):
    # Normalize the voxel length to the predicted scene scale, which is arbitrary.
    cell = extent / 400
    grid = np.floor(xyz / cell).astype(np.int64)
    _, representative = np.unique(grid, axis=0, return_index=True)
    return xyz[representative], rgb[representative], float(cell)


def run(tag, window, overlap, use_loop):
    names = [r['image'] for r in json.loads((ROOT / 'inputs.json').read_text())['records']]
    n = len(names)
    out = ROOT / 'vggt' / tag
    out.mkdir(parents=True)
    torch.set_num_threads(8)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    t = perf_counter()
    model = load_model()
    torch.cuda.synchronize()
    load_s = perf_counter() - t
    torch.cuda.reset_peak_memory_stats()
    starts = list(range(0, n - window, window - overlap)) + [n - window]
    segments = []
    clouds, colors = [], []
    stages = {'read_upload_s': 0.0, 'forward_s': 0.0, 'decode_unproject_align_s': 0.0}
    centers = np.zeros((n, 3), dtype=np.float64)
    rotations = np.zeros((n, 3, 3), dtype=np.float64)
    intrinsics = np.zeros((n, 3, 3), dtype=np.float32)
    paired_depth = paired_conf = None
    previous_end = 0
    depth_frames = []
    point_owners = []
    start = perf_counter()
    for j, first in enumerate(starts):
        enter = perf_counter()
        end = first + window
        rgb, extr, k, depth, conf, read, forward = predict(model, names[first:end])
        xyz = unproject_depth_map_to_point_map(depth, extr, k)
        c_rot = extr[:, :, :3].transpose(0, 2, 1)
        c_center = -np.einsum('nij,nj->ni', c_rot, extr[:, :, 3])
        local_depth = depth[:, 7::21, 8::27, 0].reshape(window, -1)
        local_conf = conf[:, 7::21, 8::27].reshape(window, -1)
        if paired_depth is None:
            paired_depth = np.zeros((n, local_depth.shape[1]), dtype=np.float32)
            paired_conf = np.zeros_like(paired_depth)
        if j:
            shared = previous_end - first
            sl = slice(first, previous_end)
            scale, r, shift, entry = overlap_transform(
                {'rotation': c_rot[:shared], 'center': c_center[:shared], 'depth': local_depth[:shared],
                 'conf': local_conf[:shared]}, first,
                {'rotation': rotations[sl], 'center': centers[sl]},
                {'depth': paired_depth[sl], 'conf': paired_conf[sl]})
            # Keep the earlier estimates for overlap so each frame has one camera.
        else:
            shared = 0
            scale, r, shift = 1.0, np.eye(3), np.zeros(3)
            entry = {'start_frame': 1, 'scale': scale, 'median_shared_camera_residual': 0.0}
        keep = slice(previous_end, end)
        centers[keep] = scale * c_center[shared:] @ r.T + shift
        rotations[keep] = r @ c_rot[shared:]
        intrinsics[keep] = k[shared:]
        paired_depth[keep] = scale * local_depth[shared:]
        paired_conf[keep] = local_conf[shared:]
        valid = (conf[shared:] >= np.percentile(conf[shared:], 50)) & (depth[shared:, :, :, 0] > 0)
        valid &= np.isfinite(xyz[shared:]).all(axis=-1)
        candidates = np.flatnonzero(valid.ravel())
        choose = rng.choice(candidates, min(2200*(window-shared), len(candidates)), replace=False)
        p = xyz[shared:].reshape(-1, 3)[choose]
        if use_loop:
            depth_frames.extend((scale * depth[shared:, :, :, 0]).astype(np.float16))
            point_owners.append((previous_end + choose // (xyz.shape[1] * xyz.shape[2])).astype(np.int32))
        clouds.append((scale * p @ r.T + shift).astype(np.float32))
        colors.append(rgb[shared:].reshape(-1, 3)[choose])
        previous_end = end
        done = perf_counter()
        stages['read_upload_s'] += read-enter
        stages['forward_s'] += forward-read
        stages['decode_unproject_align_s'] += done-forward
        segments.append({**entry, 'end_frame': end, 'shared_views': shared,
                         'forward_s': forward-read, 'window_s': done-enter})
        print(f'Window {j+1}/{len(starts)} frames {first+1}–{end} | {done-enter:.2f}s | scale {scale:.3f}', flush=True)

    merge_start = perf_counter()
    world_rotation = rotations.transpose(0, 2, 1)
    poses = np.concatenate([world_rotation, -np.einsum('nij,nj->ni', world_rotation, centers)[..., None]], axis=2)
    loop_start = perf_counter()
    if use_loop:
        from loop_refine import refine
        centers, rotations, clouds, loop_details = refine(
            ROOT / 'inputs', names, centers, rotations, intrinsics, depth_frames, clouds, point_owners,
        )
        world_rotation = rotations.transpose(0, 2, 1)
        poses = np.concatenate([world_rotation, -np.einsum('nij,nj->ni', world_rotation, centers)[..., None]], axis=2)
    else:
        loop_details = []
    loop_s = perf_counter() - loop_start
    extent = np.linalg.norm(centers.max(axis=0) - centers.min(axis=0))
    p, c, voxel_size = voxel_merge(np.concatenate(clouds), np.concatenate(colors), extent)
    assert previous_end == n and len(poses) == n and len(p) > 0
    assert np.isfinite(poses).all() and np.isfinite(p).all()
    assert np.allclose(np.linalg.det(world_rotation), 1, atol=0.003)
    end = perf_counter()
    np.savez(out / 'cameras.npz', names=names, w2c=poses, K=intrinsics)
    save_cloud(out / 'points.ply', p, c)
    (out / 'loop_details.json').write_text(json.dumps(loop_details, indent=2) + '\n')
    (out / 'windows.json').write_text(json.dumps(segments, indent=2) + '\n')
    metrics = {
        'version': 'VGGT-1B camera+depth BF16', 'gpu': torch.cuda.get_device_name(),
        'input_views': n, 'poses': len(poses), 'points': len(p), 'window_size': window,
        'overlap': overlap, 'windows': len(segments), 'alignment': 'shared-frame depth and pose, chained Sim(3)',
        'checkpoint_load_s': load_s, 'total_s': end-start, **stages,
        'merge_s': end-merge_start-loop_s, 'loop_s': loop_s, 'loops': len(loop_details), 'export_s': perf_counter()-end,
        'voxel_length': voxel_size, 'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30,
    }
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tag')
    parser.add_argument('--window', type=int, default=16)
    parser.add_argument('--overlap', type=int, default=8)
    parser.add_argument('--loop', action='store_true')
    args = parser.parse_args()
    run(args.tag, args.window, args.overlap, args.loop)
