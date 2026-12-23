"""Backward-compatible CLI entry point for the modular reconstruction pipeline."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from pipeline_algorithms import PREPROCESSORS, RECONSTRUCTORS, require_algorithm
from pipeline_preprocess import (VGGT_LONG_EDGE, geometry, image_sizes, make_rectifier, prepare,
                                 write_json)
from pipeline_reconstruction import build_trajectory, evaluate, prepare_sds_heatmaps, reconstruct
from workbench_config import FASTGS_REPO as FASTGS

ROOT = Path(__file__).resolve().parent


def run_pipeline(args):
    if args.holdout_every < 2 or args.iterations < 1:
        raise ValueError("Expected --holdout-every >= 2 and --iterations >= 1")
    preprocessing = getattr(args, "preprocessing", "vggt")
    reconstruction = getattr(args, "reconstruction", "fastgs")
    matching = getattr(args, "colmap_matching", "auto")
    initializer = require_algorithm(PREPROCESSORS, preprocessing)
    require_algorithm(RECONSTRUCTORS, reconstruction)
    run = args.output.resolve()
    run.mkdir(parents=True)
    write_json(run / "pipeline.json", {"version": "1.1", "preprocessing": preprocessing,
               "reconstruction": reconstruction, "repair": "none", "colmap_matching": matching,
               "iterations": args.iterations, "long_edge": args.long_edge,
               "holdout_every": args.holdout_every})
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
        log_path = run / (name + ".log")
        try:
            with log_path.open("w") as log:
                subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as error:
            with log_path.open("rb") as log:
                log.seek(max(0, log_path.stat().st_size - 8192))
                lines = [line.strip() for line in log.read().decode(errors="replace").splitlines() if line.strip()]
            detail = lines[-1] if lines else f"命令退出码 {error.returncode}"
            for prefix in ("RuntimeError: ", "ValueError: ", "FileNotFoundError: "):
                if detail.startswith(prefix):
                    detail = detail[len(prefix):]
                    break
            write_json(run / "failure.json", {"stage": name, "message": detail[:1200], "log": log_path.name})
            raise
        wall[name] = perf_counter() - started

    train, held = prepare(args, run)
    wall["prepare"] = perf_counter() - start
    # Keep the stage key and log filename for compatibility with V1.0 histories.
    geometry_command = [initializer.python, __file__, "_geometry", run, preprocessing, matching]
    if args.live_preview:
        geometry_command.append("--live-preview")
    stage("vggt", geometry_command)
    if preprocessing == "colmap":
        initialization = json.loads((run / "colmap/init/metrics.json").read_text())
        manifest_file = run / "pipeline.json"
        write_json(manifest_file, {**json.loads(manifest_file.read_text()), "initialization": initialization})
    backend = reconstruct(run, reconstruction, args.iterations, args.live_preview, stage)
    stage("evaluate", [backend.python, __file__, "_evaluate", run, str(args.iterations),
                       preprocessing, reconstruction], backend.repository)
    wall["total"] = perf_counter() - start
    write_json(run / "timings.json", wall)
    print(f"Complete: {train} train, {held} held-out frames; {run}", flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_geometry":
        options = [arg for arg in sys.argv[3:] if arg != "--live-preview"]
        algorithm = options[0] if options else "vggt"
        matching = options[1] if len(options) > 1 else "auto"
        run = Path(sys.argv[2])
        geometry(run, algorithm, matching, "--live-preview" in sys.argv[3:])
        build_trajectory(run, algorithm)
        return
    if len(sys.argv) > 1 and sys.argv[1] == "_heatmaps":
        prepare_sds_heatmaps(Path(sys.argv[2]))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "_evaluate":
        evaluate(Path(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--timestamps", type=Path, required=True, help="CSV: filename,timestamp_ns[,sha256]")
    parser.add_argument("--output", type=Path, required=True, help="A new output directory")
    parser.add_argument("--calibration", type=Path, help="OpenCV/ROS camera calibration in JSON or YAML")
    parser.add_argument("--holdout-every", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30_000)
    parser.add_argument("--long-edge", type=int, choices=(518, 896, 1280), default=VGGT_LONG_EDGE)
    parser.add_argument("--acceptance-20261201", action="store_true",
                        help="Use the original 518x294 bicubic image preprocessing")
    parser.add_argument("--live-preview", action="store_true")
    parser.add_argument("--preprocessing", choices=PREPROCESSORS, default="vggt")
    parser.add_argument("--reconstruction", choices=RECONSTRUCTORS, default="fastgs")
    parser.add_argument("--colmap-matching", choices=("auto", "exhaustive", "sequential"), default="auto")
    args = parser.parse_args()
    if args.acceptance_20261201 and (args.long_edge != VGGT_LONG_EDGE or args.preprocessing != "vggt"):
        parser.error("--acceptance-20261201 requires VGGT and --long-edge 518")
    run_pipeline(args)


if __name__ == "__main__":
    main()
