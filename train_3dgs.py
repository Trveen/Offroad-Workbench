"""Train the locally installed 3DGS implementation with workstation previews."""
from argparse import ArgumentParser
import sys
from time import perf_counter

from reconstruction_progress import TrainingPreview
from workbench_config import THREEDGS_REPO


def main():
    sys.path.insert(0, str(THREEDGS_REPO))
    import train
    parser = ArgumentParser(description=__doc__)
    model = train.ModelParams(parser)
    optimization = train.OptimizationParams(parser)
    pipeline = train.PipelineParams(parser)
    parser.add_argument("--preview-dir")
    args = parser.parse_args()
    dataset = model.extract(args)
    opt = optimization.extract(args)
    pipe = pipeline.extract(args)
    if args.preview_dir:
        preview = TrainingPreview(args.preview_dir, opt.iterations,
                                  lambda camera, cloud, params, background, _: train.render(camera, cloud, params, background))
        report = train.training_report

        def report_with_preview(writer, iteration, l1, loss, l1_loss, elapsed, testing, scene,
                                renderer, render_args, train_test_exp):
            report(writer, iteration, l1, loss, l1_loss, elapsed, testing, scene,
                   renderer, render_args, train_test_exp)
            preview(iteration, scene, pipe, render_args[1], 1.0)

        train.training_report = report_with_preview
    train.safe_state(False)
    start = perf_counter()
    train.training(dataset, opt, pipe, testing_iterations=[], saving_iterations=[opt.iterations],
                   checkpoint_iterations=[], checkpoint=None, debug_from=-1)
    print(f"Training wall time: {perf_counter() - start:.3f} s")
    print("Training complete.")


if __name__ == "__main__":
    main()
