"""Sample decoded video frames using their media timestamps."""
import argparse
import csv
from pathlib import Path

import cv2


def extract(video, output, start, duration, fps):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video}")
    images = output / "images"
    output.mkdir()
    images.mkdir()
    next_sample = start
    previous_time = float("-inf")
    count = 0
    try:
        with (output / "timestamps.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["filename", "timestamp_ns"])
            while capture.grab():
                time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if time >= start + duration:
                    break
                if time <= previous_time:
                    raise ValueError("Video decoder did not provide strictly increasing timestamps")
                previous_time = time
                if time + 1e-9 < next_sample:
                    continue
                available, image = capture.retrieve()
                if not available:
                    raise ValueError(f"Could not decode frame at {time:.3f} s")
                path = images / f"video_{count:06d}.png"
                if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f"Could not save {path}")
                writer.writerow([path.name, round(time * 1e9)])
                while next_sample <= time + 1e-9:
                    next_sample += 1 / fps
                count += 1
    finally:
        capture.release()
    if not count:
        raise ValueError("Selected video interval contains no frames")
    print(f"Exported {count} frames with timestamps relative to the video start")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start", required=True, type=float)
    parser.add_argument("--duration", required=True, type=float)
    parser.add_argument("--fps", required=True, type=float)
    args = parser.parse_args()
    extract(args.video, args.output, args.start, args.duration, args.fps)


if __name__ == "__main__":
    main()
