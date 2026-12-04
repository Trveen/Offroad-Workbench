"""Shared timed FastGS entry point for the off-road comparison."""
from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from time import perf_counter

import torch

from reconstruction_progress import TrainingPreview

ALGORITHMS = Path(__file__).resolve().parents[2] / "algorithms"
PLAIN_FASTGS = ALGORITHMS / "fastgs" / "repositories" / "FastGS"
TIMED_FASTGS = ALGORITHMS / "sds-gs" / "repositories" / "MambaVision" / "FastGS"
REPORT_ITERATIONS = (7_000, 30_000)


def main(repository=PLAIN_FASTGS, method="FastGS", configure_camera=None):
    sys.path.insert(0, str(repository))
    spec = spec_from_file_location("fastgs_timed", TIMED_FASTGS / "train_time.py")
    fastgs = module_from_spec(spec)
    spec.loader.exec_module(fastgs)

    if configure_camera:
        configure_camera()

    parser = ArgumentParser(description=f"Run the timed {method} training pipeline")
    model_args = fastgs.ModelParams(parser)
    optimization_args = fastgs.OptimizationParams(parser)
    pipeline_args = fastgs.PipelineParams(parser)
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args()
    dataset = model_args.extract(args)
    optimization = optimization_args.extract(args)
    pipeline = pipeline_args.extract(args)

    class ReportingScene(fastgs.Scene):
        @torch.no_grad()
        def save(self, iteration):
            if iteration in REPORT_ITERATIONS:
                cameras = self.getTrainCameras()
                samples = [cameras[index % len(cameras)] for index in range(5, 30, 5)]
                color = (1.0, 1.0, 1.0) if dataset.white_background else (0.0, 0.0, 0.0)
                background = torch.tensor(color, device=self.gaussians.get_xyz.device)
                errors = []
                scores = []
                for camera in samples:
                    result = fastgs.render_fastgs(camera, self.gaussians, pipeline, background, optimization.mult)
                    image = result["render"].clamp(0, 1)
                    reference = camera.original_image.clamp(0, 1)
                    errors.append(fastgs.l1_loss(image, reference).double())
                    scores.append(fastgs.psnr(image, reference).mean().double())
                print(f"[ITER {iteration}] Evaluating train: L1 {torch.stack(errors).mean().item():.9f} "
                      f"PSNR {torch.stack(scores).mean().item():.6f}")
            super().save(iteration)

    fastgs.Scene = ReportingScene
    fastgs.safe_state(False)
    print(f"Optimizing {dataset.model_path} with {method}")
    started = perf_counter()
    preview = TrainingPreview(args.preview_dir, optimization.iterations, fastgs.render_fastgs) if args.preview_dir else None
    fastgs.training(
        dataset, optimization, pipeline,
        testing_iterations=REPORT_ITERATIONS,
        saving_iterations=sorted({*REPORT_ITERATIONS, optimization.iterations}),
        checkpoint_iterations=(),
        checkpoint=None,
        debug_from=-1,
        websockets=False,
        preview_callback=preview,
    )
    print(f"Training wall time: {perf_counter() - started:.3f} s")
    print("Training complete.")


if __name__ == "__main__":
    main()
