#!/usr/bin/env python3
"""Record camera topics or export timestamped input by replaying a ROS 2 bag."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import yaml


def stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * 10**9 + stamp.nanosec


def record(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    command = ["ros2", "bag", "record", "-s", "mcap", "-o", str(args.output),
               "--topics", args.image, args.camera_info]
    try:
        result = subprocess.run(command, check=False)
    except KeyboardInterrupt:
        return
    if result.returncode not in (0, -2, 130):
        raise SystemExit(result.returncode)


def metadata(bag):
    path = bag / "metadata.yaml"
    document = yaml.safe_load(path.read_text())["rosbag2_bagfile_information"]
    return {x["topic_metadata"]["name"]: x["topic_metadata"]["type"]
            for x in document["topics_with_message_count"]}


def camera_calibration(message):
    if min(message.k[0], message.k[4]) <= 0:
        return None
    return {
        "image_width": int(message.width), "image_height": int(message.height),
        "distortion_model": str(message.distortion_model), "k": list(message.k),
        "d": list(message.d), "r": list(message.r), "p": list(message.p),
        "frame_id": message.header.frame_id,
    }


def choose_frames(rows, fps):
    import bisect

    timestamps = sorted(rows)
    base = timestamps[0]
    step = round(1e9 / fps)
    if step < 1:
        raise ValueError("Sampling rate exceeds the timestamp resolution")
    selected = []
    for target in range(base, timestamps[-1] + 1, step):
        insertion = bisect.bisect_left(timestamps, target)
        candidates = timestamps[max(0, insertion - 1):insertion + 1]
        stamp = min(candidates, key=lambda value: (abs(value - target), value))
        if not selected or selected[-1] != stamp:
            selected.append(stamp)
    return selected


def replay(args):
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

    types = metadata(args.bag)
    available = {"sensor_msgs/msg/CompressedImage": CompressedImage, "sensor_msgs/msg/Image": Image}
    image_type = available.get(types.get(args.image))
    if image_type is None:
        raise ValueError(f"Bag has no supported image topic: {args.image}")
    info_topic = args.camera_info if types.get(args.camera_info) == "sensor_msgs/msg/CameraInfo" else None
    if info_topic is None and args.calibration is None:
        raise ValueError("This bag requires --calibration because it has no selected CameraInfo topic")
    existing = {}
    if args.selection:
        with args.selection.open(newline="") as stream:
            existing = {int(row["timestamp_ns"]):row["sha256"] for row in csv.DictReader(stream)}
        if not existing:
            raise ValueError("Empty selection CSV")

    out = args.output.resolve()
    out.mkdir(parents=True)
    images = out / "images"
    images.mkdir()
    duration = args.duration
    os.environ["ROS_DOMAIN_ID"] = str(args.domain)
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    rclpy.init(args=[])
    node = rclpy.create_node("fastgs_camera_replay")
    camera_infos = {}
    rows = {}
    failures = []
    invalid_stamps = 0
    received = 0

    with TemporaryDirectory(prefix=".replay-", dir=out) as temp:
        spool = Path(temp)

        def add_image(message):
            nonlocal received, invalid_stamps
            received += 1
            stamp = stamp_ns(message)
            if stamp <= 0:
                invalid_stamps += 1
                return
            if existing and stamp not in existing:
                return
            try:
                if isinstance(message, CompressedImage):
                    data = bytes(message.data)
                    if data.startswith(b"\xff\xd8"):
                        suffix = ".jpg"
                    elif data.startswith(b"\x89PNG\r\n\x1a\n"):
                        suffix = ".png"
                    else:
                        raise ValueError(f"Unsupported compressed image format: {message.format}")
                else:
                    from cv_bridge import CvBridge
                    import cv2
                    array = CvBridge().imgmsg_to_cv2(message, desired_encoding="bgr8")
                    success, png = cv2.imencode(".png", array)
                    if not success:
                        raise ValueError("Failed to encode the raw RGB frame")
                    data, suffix = png.tobytes(), ".png"
                digest = hashlib.sha256(data).hexdigest()
                if existing and digest != existing[stamp]:
                    raise ValueError(f"Frame hash differs at capture timestamp {stamp}")
                if stamp in rows:
                    if rows[stamp][1] != digest:
                        raise ValueError(f"Different images share capture timestamp {stamp}")
                    return
                path = spool / f"{stamp}{suffix}"
                path.write_bytes(data)
                rows[stamp] = (path, digest)
            except (ValueError, OSError) as error:
                failures.append(str(error))

        def add_info(message):
            calibration = camera_calibration(message)
            if calibration is not None:
                camera_infos[stamp_ns(message)] = calibration

        qos = QoSProfile(depth=128, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.VOLATILE)
        node.create_subscription(image_type, args.image, add_image, qos)
        topics = [args.image]
        if info_topic:
            node.create_subscription(CameraInfo, info_topic, add_info, qos)
            topics.append(info_topic)
        cfg = spool / "qos.yaml"
        cfg.write_text(yaml.safe_dump({topic: {"history": "keep_last", "depth": 128,
                                              "reliability": "reliable", "durability": "volatile"}
                                       for topic in topics}))
        command = ["ros2", "bag", "play", str(args.bag), "--topics", *topics,
                   "--start-offset", str(args.start), "--playback-duration", str(duration),
                   "--rate", str(args.rate), "--delay", "2", "--qos-profile-overrides-path", str(cfg)]
        with (out / "rosbag-play.log").open("w") as log:
            player = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = monotonic() + duration / args.rate + 35
                while player.poll() is None:
                    rclpy.spin_once(node, timeout_sec=0.1)
                    if monotonic() > deadline:
                        raise TimeoutError("rosbag2 play exceeded the replay deadline")
                drain = monotonic() + 0.6
                while monotonic() < drain:
                    rclpy.spin_once(node, timeout_sec=0.05)
                if player.returncode != 0:
                    raise RuntimeError(f"rosbag2 play returned {player.returncode}")
            finally:
                if player.poll() is None:
                    player.terminate()
                    try:
                        player.wait(4)
                    except subprocess.TimeoutExpired:
                        player.kill()
                        player.wait()
                node.destroy_node()
                rclpy.shutdown()
        if failures:
            raise ValueError(failures[0])
        if not rows:
            raise ValueError("Replay yielded no timestamped images on the requested topic")
        if invalid_stamps:
            raise ValueError(f"{invalid_stamps} image messages have missing capture timestamps")
        if existing and set(rows) != set(existing):
            raise ValueError(f"Replay missed {len(set(existing) - set(rows))} selected image(s)")
        selected = sorted(existing) if existing else choose_frames(rows, args.fps)
        with (out / "timestamps.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["filename", "timestamp_ns", "sha256"])
            for stamp in selected:
                source, digest = rows[stamp]
                target = images / source.name
                source.rename(target)
                writer.writerow([target.name, stamp, digest])

    if camera_infos:
        values = list(camera_infos.values())
        if any(value != values[0] for value in values):
            raise ValueError("CameraInfo changed during this replay; use a separately calibrated clip")
        (out / "calibration.json").write_text(json.dumps(values[0], indent=2) + "\n")
        (out / "camera_info.json").write_text(json.dumps(camera_infos, indent=2) + "\n")
        calibration_source = info_topic
        calibration_name = "calibration.json"
    elif args.calibration:
        calibration_name = "calibration" + args.calibration.suffix
        shutil.copyfile(args.calibration, out / calibration_name)
        calibration_source = str(args.calibration.resolve())
    else:
        raise ValueError("The recorded CameraInfo topic did not deliver valid calibration during this window")
    summary = {
        "bag": str(args.bag.resolve()), "image_topic": args.image, "received_images": received,
        "selected_images": len(selected), "start": args.start, "duration": args.duration,
        "timestamps": "sensor_msgs header.stamp (capture time)",
        "calibration_source": calibration_source, "calibration": calibration_name,
    }
    (out / "replay.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("record", "replay"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("--image", required=True)
        cmd.add_argument("--camera-info", default="/camera_info")
        cmd.add_argument("--output", required=True, type=Path)
        if mode == "replay":
            cmd.add_argument("--bag", type=Path, required=True)
            cmd.add_argument("--start", type=float, default=0)
            cmd.add_argument("--duration", type=float, default=20)
            cmd.add_argument("--rate", type=float, default=2)
            cmd.add_argument("--fps", type=float, default=1.5)
            cmd.add_argument("--domain", type=int, default=76)
            cmd.add_argument("--calibration", type=Path)
            cmd.add_argument("--selection", type=Path, help="Optional exact capture-timestamp and SHA-256 selection CSV")
    args = parser.parse_args()
    if args.mode == "record":
        record(args)
    else:
        if min(args.duration, args.rate, args.fps) <= 0 or args.start < 0:
            parser.error("Replay duration, speed, and FPS must be positive, and the start must be nonnegative")
        replay(args)


if __name__ == "__main__":
    main()
