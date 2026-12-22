#!/usr/bin/env python3
"""Run on the vehicle. Only loopback is exposed; forward it over SSH."""
import argparse
import zipfile
import tempfile
import bisect
import json
import re
import shutil
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

import cv2
import numpy as np

TOPIC = "/stereo/rgb_left/compressed"


class Camera:
    def __init__(self, root, demo=False):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.demo = demo
        self.active = self.latest = None
        self.error = ""
        self.last = 0
        self.sessions = {}
        for folder in sorted(root.glob("????????-??????-??????")):
            if folder.is_dir() and not folder.is_symlink() and re.fullmatch(r"\d{8}-\d{6}-\d{6}", folder.name):
                stamps = sorted(int(f.stem) for f in folder.glob("*.jpg") if f.stem.isdigit() and not f.is_symlink())
                if stamps:
                    self.sessions[folder.name] = stamps

    def push(self, stamp, jpeg):
        if not jpeg.startswith(b"\xff\xd8") or stamp <= 0:
            self.error = "需要带有效 ROS 时间戳的 JPEG"
            return
        with self.lock:
            self.latest, self.last = jpeg, time.monotonic()
            if not self.active:
                return
            seq = self.sessions[self.active]
            file = self.root / self.active / f"{stamp}.jpg"
            try:
                if seq and stamp <= seq[-1]:
                    raise ValueError("时间戳重复或回退，录像已停止")
                if len(seq) % 20 == 0 and shutil.disk_usage(self.root).free < 5 * 1024**3:
                    raise ValueError("剩余空间不足 5 GiB，录像已停止")
                tmp = file.with_suffix(".tmp")
                tmp.write_bytes(jpeg)
                tmp.replace(file)
                seq.append(stamp)
            except (OSError, ValueError) as exc:
                self.active, self.error = None, str(exc)

    def status(self, action):
        with self.lock:
            live = time.monotonic() - self.last < 2 and self.latest is not None
            if action == "start" and not self.active:
                if not live:
                    raise ValueError("尚未收到左目图像")
                name = time.strftime("%Y%m%d-%H%M%S-") + f"{time.time_ns()//1000%1000000:06d}"
                (self.root / name).mkdir()
                self.active, self.error = name, ""
                self.sessions[name] = []
            if action == "stop":
                self.active = None
            return dict(live=live, demo=self.demo, active=self.active, error=self.error,
                        free=round(shutil.disk_usage(self.root).free / 1024**3, 1),
                        sessions=[dict(id=k, frames=len(v), duration=(v[-1]-v[0])/1e9 if v else 0)
                                  for k,v in reversed(self.sessions.items()) if v or k == self.active])

    def select(self, args, single=False):
        name = args["id"]
        with self.lock:
            stamps = self.sessions[name].copy()
        if not stamps:
            raise ValueError("尚无录像帧")
        base = stamps[0]
        start = base + round(float(args["start"])*1e9)
        if single:
            i = min(len(stamps)-1, bisect.bisect_left(stamps, start))
            return self.root / name / f"{stamps[i]}.jpg"
        end = base + round(float(args["end"])*1e9)
        fps = float(args["fps"])
        if not (base <= start < end <= stamps[-1]+1000000 and end-start <= 600e9 and .1 <= fps <= 10):
            raise ValueError("请在录像内选择至多 600 秒，抽帧率 0.1 至 10 FPS")
        picked = []
        for target in range(start, end, round(1e9/fps)):
            idx = bisect.bisect_left(stamps, target)
            if idx < len(stamps) and stamps[idx] < end and (not picked or picked[-1] != stamps[idx]):
                picked.append(stamps[idx])
        if not 12 <= len(picked) <= 600:
            raise ValueError(f"实际选中 {len(picked)} 帧，请调整至 12～600 帧")
        return [(s, self.root / name / f"{s}.jpg") for s in picked]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, data, mime="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != "127.0.0.1:18765":
            return self.send_error(403)
        assets = {"/": ("baha_local.html","text/html; charset=utf-8"),
                  "/style.css": ("style.css","text/css"),
                  "/baha.js": ("baha.js","text/javascript")}
        if self.path not in assets:
            return self.send_error(404)
        name,mime = assets[self.path]
        self.reply(Path(__file__).with_name(name).read_bytes(), mime)

    def do_POST(self):
        origin = self.headers.get("Origin")
        if (self.headers.get("Host") != "127.0.0.1:18765" or
                self.headers.get("X-Baha-Client") != "workbench" or
                origin not in (None,"http://127.0.0.1:18765")):
            return self.send_error(403)
        cam = self.server.camera
        url = urlsplit(self.path)
        args = {k:v[0] for k,v in parse_qs(url.query).items()}
        op = url.path[1:]
        try:
            if op in ("status", "start", "stop"):
                return self.reply(json.dumps(cam.status(op)).encode())
            if op == "frame":
                jpg = cam.select(args, True).read_bytes() if args.get("id") else cam.latest
                if not jpg:
                    raise ValueError("等待图像")
                if not jpg.startswith(b"\xff\xd8") or not jpg.endswith(b"\xff\xd9"):
                    raise ValueError("JPEG 数据不完整")
                return self.reply(jpg, "image/jpeg")
            if op == "export":
                files = cam.select(args)
                folder = cam.root / "exports"
                folder.mkdir(exist_ok=True)
                if shutil.disk_usage(folder).free < 5*1024**3 + sum(p.stat().st_size for _,p in files):
                    raise ValueError("剩余空间不足，无法打包")
                with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temp:
                    path = Path(temp.name)
                dest = folder / f"clip-{args['id']}-{path.name}.zip"
                try:
                    with zipfile.ZipFile(path, "w") as archive:
                        lines = ["filename,timestamp_ns"]
                        for i,(stamp,file) in enumerate(files):
                            name = f"frame_{i:06d}.jpg"
                            archive.write(file, "images/"+name)
                            lines.append(f"{name},{stamp}")
                        archive.writestr("timestamps.csv", chr(10).join(lines)+chr(10))
                        archive.writestr("selection.json",json.dumps(dict(args,demo=cam.demo)))
                    path.replace(dest)
                finally:
                    path.unlink(missing_ok=True)
                return self.reply(json.dumps(dict(path=str(dest),frames=len(files))).encode())
            if op != "clip":
                raise ValueError("未知操作")
            files = cam.select(args)
        except (KeyError, ValueError, OSError, OverflowError) as exc:
            return self.reply(json.dumps({"error":str(exc)}).encode(), code=400)
        self.send_response(200)
        self.send_header("X-Frames", str(len(files)))
        self.end_headers()
        for stamp, path in files:
            data = path.read_bytes()
            self.wfile.write(struct.pack("!QI", stamp, len(data)))
            self.wfile.write(data)


def simulate(cam):
    i = 0
    while True:
        img = np.zeros((960,1280,3), np.uint8)
        img[:] = (43,37,28)
        for x in range(-200,1500,160):
            cv2.line(img,(640,390),(x+i*5%160,960),(98,90,68),3)
        cv2.circle(img,(160+(i*9)%960,330),72,(158,222,145),-1)
        cv2.putText(img,f"DEMO  /  {i:06d}",(65,120),0,2,(245,245,245),4)
        cam.push(time.time_ns(), cv2.imencode(".jpg",img)[1].tobytes())
        i += 1
        time.sleep(.1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo",action="store_true")
    parser.add_argument("--root",type=Path)
    opts = parser.parse_args()
    cam = Camera(opts.root or Path.home()/("baha_demo" if opts.demo else "baha_recordings"), opts.demo)
    with ThreadingHTTPServer(("127.0.0.1",18765), Handler) as server:
        server.camera = cam
        print("127.0.0.1:18765", cam.root, "DEMO" if opts.demo else TOPIC, flush=True)
        if opts.demo:
            threading.Thread(target=simulate,args=(cam,),daemon=True).start()
            server.serve_forever()
        else:
            import rclpy
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import CompressedImage
            rclpy.init()
            node = rclpy.create_node("baha_workbench_camera")
            def receive(msg):
                t = msg.header.stamp
                cam.push(t.sec*10**9+t.nanosec, bytes(msg.data))
            node.create_subscription(CompressedImage,TOPIC,receive,qos_profile_sensor_data)
            threading.Thread(target=server.serve_forever,daemon=True).start()
            try:
                rclpy.spin(node)
            finally:
                server.shutdown()
                node.destroy_node()
                rclpy.try_shutdown()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
