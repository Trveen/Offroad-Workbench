import argparse

import cv2
import numpy as np
from PIL import Image

from run_difix import PILOT_FRAMES, ROOT, training_pairs, video_pairs


def smoothstep(low, high, value):
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def soft_mask(before, after, target):
    # Suppress small registration and texture differences before scoring the local correction.
    sigma = max(1.7, before.shape[1] / 320)
    original, fixed, reference = (cv2.GaussianBlur(image, (0, 0), sigma) for image in (before, after, target))
    error_before = np.mean(np.abs(original - reference), axis=2)
    error_after = np.mean(np.abs(fixed - reference), axis=2)
    high_error = smoothstep(13, 29, error_before)
    improved = smoothstep(1.5, 9, error_before - error_after)
    return cv2.GaussianBlur(high_error * improved, (0, 0), sigma * 1.4)


def run(mode):
    training = mode == 'train'
    dataset = ROOT / ('training' if training else 'video')
    output = dataset / 'selective' / 'frames'
    output.mkdir(parents=True, exist_ok=True)
    pairs = training_pairs() if training else video_pairs(PILOT_FRAMES if mode == 'pilot' else None)
    coverage = []
    cv2.setNumThreads(4)
    for index, render, reference in pairs:
        filename = f'{index:05}.png'
        with Image.open(dataset / 'frames' / filename) as fixed:
            before, after, target = (np.asarray(image, dtype=np.float32) for image in (render, fixed.convert('RGB'), reference))
        mask = soft_mask(before, after, target)
        blended = np.rint(before + mask[:, :, None] * (after - before)).clip(0, 255).astype(np.uint8)
        destination = output / filename
        temp = destination.with_suffix('.tmp')
        Image.fromarray(blended).save(temp, format='PNG')
        temp.replace(destination)
        coverage.append(float(mask.mean()))
    print(f'{mode}: {len(coverage)} frames, mean blend weight {np.mean(coverage):.3f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('train', 'pilot', 'video'))
    run(parser.parse_args().mode)
