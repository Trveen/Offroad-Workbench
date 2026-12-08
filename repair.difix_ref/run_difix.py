import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from workbench_config import DIFIX_REPO, DIFIX_RUNTIME, DIFIX_WEIGHTS

sys.path[:0] = [str(DIFIX_RUNTIME), str(DIFIX_REPO / 'src')]
from pipeline_difix import DifixPipeline

INPUT = ROOT.parent / 'run.fastgs_sds'
PAIRS = INPUT / 'model/train/ours_30000'
VIDEO = INPUT / 'daylight-tight-turn-input-vs-fastgs-sds.mp4'
HEADER_HEIGHT = 44
PILOT_FRAMES = {0, 36, 72, 145, *range(176, 187), 217, *range(248, 259), 290, 326, 399}


def training_pairs():
    for path in sorted((PAIRS / 'renders').glob('*.png')):
        with Image.open(path) as render, Image.open(PAIRS / 'gt' / path.name) as reference:
            yield int(path.stem), render.convert('RGB'), reference.convert('RGB')


def video_pairs(selected):
    capture = cv2.VideoCapture(str(VIDEO))
    if not capture.isOpened():
        raise RuntimeError(f'Cannot open {VIDEO}')
    try:
        count = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        for index in range(count):
            success, frame = capture.read()
            if not success:
                raise RuntimeError(f'Could not decode frame {index} of {count}')
            if selected is not None and index not in selected:
                continue
            frame = cv2.cvtColor(frame[HEADER_HEIGHT:], cv2.COLOR_BGR2RGB)
            middle = frame.shape[1] // 2
            yield index, Image.fromarray(frame[:, middle:]), Image.fromarray(frame[:, :middle])
    finally:
        capture.release()


def pad_image(image):
    width, height = image.size
    pad_width, pad_height = (-width) % 8, (-height) % 8
    pixels = np.pad(np.asarray(image), ((0, pad_height), (0, pad_width), (0, 0)), mode='edge')
    return Image.fromarray(pixels)


@torch.inference_mode()
def repair(pipe, render, reference):
    if reference.size != render.size:
        raise ValueError(f'Mismatched render and reference sizes: {render.size}, {reference.size}')
    padded = pad_image(render)
    output = pipe(
        'remove degradation', image=padded, ref_image=pad_image(reference),
        width=padded.width, height=padded.height, num_inference_steps=1,
        timesteps=[199], guidance_scale=0.0, generator=torch.Generator(device='cuda').manual_seed(42),
    ).images[0]
    return output.crop((0, 0, render.width, render.height))


def run(pipe, pairs, output, report_frequency):
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    processed = 0
    for index, render, reference in pairs:
        path = output / f'{index:05}.png'
        if path.is_file():
            continue
        result = repair(pipe, render, reference)
        temp = path.with_suffix('.tmp')
        result.save(temp, format='PNG')
        temp.replace(path)
        processed += 1
        if processed == 1 or processed % report_frequency == 0:
            print(f'{output.parent.name}: {processed} new frames, latest {index:05}, {time.monotonic() - start:.1f}s', flush=True)
    print(f'{output.parent.name}: saved {processed} new frames in {time.monotonic() - start:.1f}s', flush=True)


def load_pipeline():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    pipe = DifixPipeline.from_pretrained(
        str(DIFIX_WEIGHTS), local_files_only=True, trust_remote_code=True,
        torch_dtype=torch.float32, use_safetensors=True,
    ).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    return pipe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('train', 'pilot', 'video'))
    args = parser.parse_args()
    pipe = load_pipeline()
    if args.mode == 'train':
        run(pipe, training_pairs(), ROOT / 'training/frames', 10)
    elif args.mode == 'pilot':
        run(pipe, video_pairs(PILOT_FRAMES), ROOT / 'video/frames', 8)
    else:
        run(pipe, video_pairs(None), ROOT / 'video/frames', 25)
    print(f'Peak GPU allocation: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB', flush=True)


if __name__ == '__main__':
    main()
