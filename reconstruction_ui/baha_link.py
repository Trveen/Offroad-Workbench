"""Bounded Workbench client for the vehicle loopback service."""
import csv
from http.client import HTTPConnection, HTTPException
import json
import os
import subprocess
import time
from threading import Lock
from pathlib import Path
import shutil
import struct
import tempfile
from urllib.parse import urlencode


def read_exact(response, n):
    data = response.read(n)
    if len(data) != n:
        raise ValueError("传输中断，请重新导入片段")
    return data


def download(response, root, args):
    count = int(response.getheader("X-Frames", "0"))
    if not 12 <= count <= 600:
        raise ValueError("车端返回的帧数异常")
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="clip-", dir=root))
    try:
        images = folder/"images"
        images.mkdir()
        stamps = folder/"timestamps.csv"
        previous = 0
        with stamps.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["filename","timestamp_ns"])
            for i in range(count):
                stamp,size = struct.unpack("!QI",read_exact(response,12))
                if stamp <= previous or not 4 <= size <= 4*1024**2:
                    raise ValueError("车端帧长或时间戳异常")
                jpg = read_exact(response,size)
                if not jpg.startswith(b"\xff\xd8") or not jpg.endswith(b"\xff\xd9"):
                    raise ValueError("收到不完整的 JPEG")
                name = f"frame_{i:06d}.jpg"
                (images/name).write_bytes(jpg)
                writer.writerow([name,stamp])
                previous = stamp
        (folder/"selection.json").write_text(json.dumps(args,indent=2))
        return dict(images=str(images), timestamps=str(stamps), frames=count)
    except Exception:
        shutil.rmtree(folder)
        raise


def preview(handler):
    conn = HTTPConnection("127.0.0.1",18766,timeout=15)
    started = False
    try:
        conn.request("POST","/stream",headers={"X-Baha-Client":"workbench"})
        with conn.getresponse() as response:
            if response.status != 200 or response.getheader("Content-Type") != "application/x-baha-jpeg":
                return handler.send_json({"error":"车端视频流未就绪"},503)
            handler.close_connection = True
            started = True
            handler.send_response(200)
            handler.send_header("Content-Type","application/x-baha-jpeg")
            handler.send_header("Cache-Control","no-store")
            handler.send_header("Connection","close")
            handler.send_header("X-Accel-Buffering","no")
            handler.end_headers()
            while data := response.read1(16384):
                handler.wfile.write(data)
    except (OSError, HTTPException):
        if not started:
            handler.send_json({"error":"车端视频通道不可用"},502)
    finally:
        conn.close()



# The Workbench server runs on the vehicle and starts the camera only on request.
CAR_ROOT = Path(__file__).resolve().parent.parent
STATE_ROOT = Path(os.environ.get("WORKBENCH_STATE_DIR", CAR_ROOT))
START_LOG = STATE_ROOT / "camera.log"
_start_lock = Lock()
_camera_process = None


def camera_status():
    conn = HTTPConnection("127.0.0.1", 18765, timeout=2)
    try:
        conn.request("POST", "/status", headers={"X-Baha-Client": "workbench"})
        with conn.getresponse() as response:
            if response.status == 200:
                state = json.loads(response.read(2**20))
                if isinstance(state, dict) and isinstance(state.get("sessions"), list):
                    return state
    except (OSError, HTTPException, ValueError):
        pass
    finally:
        conn.close()
    return None


def camera_start_error():
    try:
        with START_LOG.open("rb") as stream:
            stream.seek(max(0, START_LOG.stat().st_size - 2048))
            return stream.read().decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def connect_camera():
    global _camera_process
    with _start_lock:
        state = camera_status()
        if state and state.get("live"):
            if state.get("demo"):
                raise ValueError("当前运行的是模拟采集服务，请结束模拟服务后重试")
            return state
        if state is None and (_camera_process is None or _camera_process.poll() is not None):
            STATE_ROOT.mkdir(parents=True, exist_ok=True)
            with START_LOG.open("ab") as log:
                log.write(b"\n===== Workbench camera start =====\n")
                log.flush()
                _camera_process = subprocess.Popen(
                    ["/bin/bash", str(CAR_ROOT / "camera.sh")],
                    cwd=CAR_ROOT,
                    env={**os.environ, "BAHA_WEB_START": "1"},
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            state = camera_status()
            if state and state.get("demo"):
                raise ValueError("当前运行的是模拟采集服务，请结束模拟服务后重试")
            if state and state.get("live"):
                return state
            if state is None and _camera_process is not None and _camera_process.poll() is not None:
                # A manual or concurrent startup may have acquired the lock first.
                if _camera_process.returncode != 0:
                    raise ValueError("相机启动失败。 " + camera_start_error())
            time.sleep(0.5)
        if state is not None:
            raise ValueError("采集服务已响应，但尚无左目图像。请检查相机供电和网线后重试。")
        raise ValueError("采集服务启动超时。 " + camera_start_error())


def camera(handler, args):
    op = args.get("op")
    if op == "connect":
        try:
            return handler.send_json(connect_camera())
        except (OSError, ValueError) as exc:
            return handler.send_json({"error": str(exc)}, 503)
    if op == "stream":
        return preview(handler)
    if op not in ("status","frame","start","stop","clip"):
        return handler.send_json({"error":"未知采集请求"},400)
    conn = HTTPConnection("127.0.0.1",18765,timeout=30 if op in ("frame", "clip") else 16)
    try:
        conn.request("POST","/"+op+"?"+urlencode(args),headers={"X-Baha-Client":"workbench"})
        r = conn.getresponse()
        if r.status != 200:
            raise ValueError(json.loads(r.read(4096)).get("error","车端请求失败"))
        if op == "frame":
            return handler.send_bytes(r.read(2**20),"image/jpeg")
        if op == "clip":
            return handler.send_json(download(r,handler.server.console.runs/"camera-clips",args))
        handler.send_json(json.loads(r.read(2**20)))
    except TimeoutError:
        handler.send_json({"error":"车端响应超时，请检查网络延迟"},504)
    except (OSError, HTTPException):
        handler.send_json({"error":"无法连接车端，请检查采集服务与 SSH 隧道"},502)
    except ValueError as exc:
        handler.send_json({"error":str(exc)},400)
    finally:
        conn.close()
