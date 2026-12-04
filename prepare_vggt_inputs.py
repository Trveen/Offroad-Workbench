"""Prepare the 30 daylight tight-turn frames and their VGGT initialization."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from PIL import Image

EXPERIMENTS = Path(__file__).resolve().parents[1]
FRAME_ROOT = (
    EXPERIMENTS.parent / "datasets" / "custom" / "offroad_3dgs_clips_20261124" / "frames_3dgs"
)
CLIP = "01-daylight-tight-turn"
RATE = "1.5fps"
SIZE = (518, 294)
FRAME_COUNT = 30


def prepare_frames(run):
    manifest = json.loads((FRAME_ROOT / "manifest.json").read_text())
    clip = next(item for item in manifest["clips"] if item["clip"] == CLIP)
    sampled = clip["rates"][RATE]
    source_dir = FRAME_ROOT / CLIP / RATE / "images"
    if (FRAME_ROOT / sampled["image_directory"]) != source_dir:
        raise ValueError("The manifest points outside the selected clip and frame rate")
    source_images = sampled["images"]
    if sampled["frames"] != FRAME_COUNT or len(source_images) != FRAME_COUNT:
        raise ValueError(f"Expected {FRAME_COUNT} frames for {CLIP}/{RATE}")

    image_dir = run / "scene" / "images"
    image_dir.mkdir(parents=True)
    records = []
    for item in source_images:
        source = source_dir / item["filename"]
        if sha256(source.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Source frame differs from the manifest: {source}")
        name = f"{source.stem}.png"
        with Image.open(source) as rgb:
            rgb.convert("RGB").resize(SIZE, Image.Resampling.BICUBIC).save(image_dir / name)
        records.append({"image": name, "source": str(source), "time_s": item["actual_clip_time_s"]})

    (run / "inputs").symlink_to(Path("scene") / "images", target_is_directory=True)
    (run / "inputs.json").write_text(json.dumps({"size": SIZE, "records": records}, indent=2) + "\n")
    print(f"Prepared {len(records)} frames from {source_dir}")


def prepare_geometry(run):
    sys.path.insert(0, str(EXPERIMENTS / "garden_dj_vggt_sds_smoke"))
    from prepare_scene import vggt_run, write_sparse_model

    sparse = run / "scene" / "sparse" / "0"
    sparse.mkdir(parents=True)
    # Run the existing VGGT pipeline on this scene only, with all 30 frames in one window.
    vggt_run.ROOT = run
    vggt_run.run("init", window=FRAME_COUNT, overlap=FRAME_COUNT // 2, use_loop=False)
    write_sparse_model(run / "vggt" / "init", sparse)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {"frames": prepare_frames, "geometry": prepare_geometry}
    parser.add_argument("stage", choices=stages)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    stages[args.stage](args.run.resolve())


if __name__ == "__main__":
    main()
