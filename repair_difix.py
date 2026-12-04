"""Apply the local Difix reference model to an existing FastGS reconstruction."""
import argparse
from bisect import bisect_left
import json
import math
from pathlib import Path
import sys
from time import perf_counter

from reconstruction_progress import publish_json

EXPERIMENT = Path(__file__).resolve().parent / "repair.difix_ref"
MODES = ("full", "selected", "both")


def reference_for(stamp, times, training):
    index = bisect_left(times, stamp)
    candidates = training[max(0, index - 1):index + 1]
    return min(candidates, key=lambda row: abs(row["timestamp_ns"] - stamp))


def repair_tools():
    sys.path[:0] = [str(EXPERIMENT / path) for path in ("runtime", "upstream-difix/src", ".")]
    from blend_artifacts import soft_mask
    from run_difix import load_pipeline, repair
    return load_pipeline, repair, soft_mask


def blend_selected(before, fixed, guide, soft_mask):
    import numpy as np
    from PIL import Image

    original, repaired, reference = (np.asarray(image, dtype=np.float32) for image in (before, fixed, guide))
    mask = soft_mask(original, repaired, reference)
    blended = (original + mask[:, :, None] * (repaired - original)).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def process(run, mode, load_pipeline, repair, soft_mask):
    import numpy as np
    from PIL import Image

    out = run / "difix"
    out.mkdir(exist_ok=True)
    report_path = out / "report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {
        "reference_source": "nearest training frame by capture timestamp",
        "modes": {},
    }
    requested = ("full", "selected") if mode == "both" else (mode,)
    pending = [key for key in requested if key not in report["modes"]]
    progress = out / "progress.json"
    training = sorted(json.loads((run / "inputs.json").read_text())["records"], key=lambda row: row["timestamp_ns"])
    held = json.loads((run / "holdout.json").read_text())["records"]
    if not training or not held:
        raise ValueError("Difix requires training references and held-out renders")
    times = [row["timestamp_ns"] for row in training]
    if not pending:
        publish_json(progress, {"done": len(held), "total": len(held)})
        print("The requested repair outputs already exist.", flush=True)
        return
    publish_json(progress, {"done": 0, "total": len(held)})
    for key in pending:
        (out / key).mkdir(exist_ok=True)
    use_cached_full = pending == ["selected"] and "full" in report["modes"]
    started = perf_counter()
    pipe = None if use_cached_full else load_pipeline()
    scores = {key: [] for key in pending}
    for index, frame in enumerate(held, start=1):
        name = frame["image"]
        reference = reference_for(frame["timestamp_ns"], times, training)["image"]
        with Image.open(run / "holdout/renders" / name) as image, Image.open(run / "scene/images" / reference) as guide:
            before = image.convert("RGB")
            guide = guide.convert("RGB")
        if use_cached_full:
            with Image.open(out / "full" / name) as image:
                fixed = image.convert("RGB")
        else:
            fixed = repair(pipe, before, guide)
        variants = {"full": fixed}
        if "selected" in pending:
            variants["selected"] = blend_selected(before, fixed, guide, soft_mask)
        # The holdout original is opened only after both outputs have been computed.
        with Image.open(run / "holdout/gt" / name) as target:
            truth = np.asarray(target.convert("RGB"), dtype=np.float32)
        for key in pending:
            fixed_image = variants[key]
            destination = out / key / name
            temporary = destination.with_suffix(".tmp")
            fixed_image.save(temporary, format="PNG")
            temporary.replace(destination)
            mse = np.mean((np.asarray(fixed_image, dtype=np.float32) - truth) ** 2) / 255**2
            scores[key].append({"image": name, "reference": reference,
                                "psnr_db": -10 * math.log10(max(mse, 1e-16))})
        publish_json(progress, {"done": index, "total": len(held)})
        print(f"Difix {index}/{len(held)} {name} (guide: {reference})", flush=True)
    for key in pending:
        report["modes"][key] = {
            "mean_psnr_db": sum(item["psnr_db"] for item in scores[key]) / len(held),
            "frames": scores[key],
        }
    report["last_wall_s"] = perf_counter() - started
    publish_json(report_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--mode", required=True, choices=MODES)
    args = parser.parse_args()
    process(args.run, args.mode, *repair_tools())


if __name__ == "__main__":
    main()
