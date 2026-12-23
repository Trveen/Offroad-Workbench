#!/usr/bin/env python3
"""Local web console for the existing VGGT + FastGS pipeline."""
import argparse
from datetime import datetime, timedelta
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
from threading import Event, Lock, Thread
from time import monotonic
from urllib.parse import parse_qs, unquote, urlsplit
import webbrowser

UI = Path(__file__).resolve().parent
ROOT = UI.parent
sys.path.insert(0, str(ROOT))
from workbench_config import ROS_SETUP, SIBR, VGGT_PYTHON
from pipeline_algorithms import RECONSTRUCTORS, REPAIRS, catalog, reconstruction_for, selection
from pipeline_repair import IMAGE_REPAIR_MODES, image_repair_command, refinement_command, repair_available

DIFIX_MODES = IMAGE_REPAIR_MODES
STAGES = ("source", "prepare", "vggt", "heatmaps", "train", "render", "evaluate", "difix", "difix3d")
SCENES = {
    "01-daylight-tight-turn": "白天急转弯",
    "02-sunset-puddle-turn": "黄昏积水",
    "03-daylight-tree-bend-return": "白天弯道",
}
MODES = {"bag", "images", "video", "record"}
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/baha.js": ("baha.js", "text/javascript; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/viewer": ("viewer.html", "text/html; charset=utf-8"),
    "/viewer.css": ("viewer.css", "text/css; charset=utf-8"),
    "/viewer.js": ("viewer.js", "text/javascript; charset=utf-8"),
}
for vendor in ("three.module.min.js", "three.core.min.js", "spark.module.min.js",
               "controls/OrbitControls.js", "postprocessing/Pass.js"):
    STATIC["/viewer_vendor/" + vendor] = ("viewer_vendor/" + vendor, "text/javascript; charset=utf-8")
ASSET_RE = re.compile(
    r"(?:holdout/(?:gt|renders)/frame_\d+\.png|model/point_cloud/iteration_\d+/point_cloud\.ply"
    r"|preview\.jpg|trajectory\.(?:csv|json)|metrics\.json|timings\.json|pipeline\.json"
    r"|scene/images/frame_\d+\.png|progress/(?:initial|train_\d+)\.jpg"
    r"|difix/(?:(?:full|selected)/frame_\d+\.png|report\.json)"
    r"|difix3d/\d{8}-\d{6}/(?:model/point_cloud/iteration_\d+/point_cloud\.ply|report\.json|renders/frame_\d+\.png)"
    r"|bag/metadata\.yaml|source/(?:timestamps\.csv|calibration\.(?:yaml|yml|json)))"
)
ROS_RUN = ["bash", "-c", 'source "$1" && shift && exec "$@"', "reconstruction-ui",
           str(ROS_SETUP), "/usr/bin/python3", str(ROOT / "ros_camera.py")]


class ValidationError(ValueError):
    pass


def read_json(path):
    if path.is_file():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            # Pipeline reports can be polled while their producing process writes them.
            pass
    return {}


def save_json(path, data):
    temporary = path.with_name("." + path.name)
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)



class GpuMonitor:
    """Record sampled device-wide VRAM use during the reconstruction subprocess."""

    def __init__(self, path):
        self.path = path
        self.started = monotonic()
        self.stop_event = Event()
        self.thread = Thread(target=self.collect, daemon=True)
        self.data = {"samples": 0, "interval_seconds": 0.5, "state": "running"}
        self.finished = False

    def sample(self):
        try:
            result = subprocess.run(
                ["nvidia-smi", "--id=0", "--query-gpu=name,memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2, check=True,
            )
            name, used, total = [part.strip() for part in result.stdout.strip().split(",")]
            used, total = int(used), int(total)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            self.data["error"] = str(exc)
        else:
            self.data.pop("error", None)
            if self.data["samples"] == 0:
                self.data["baseline_mib"] = used
                self.data["peak_mib"] = used
            self.data.update(
                device=name, used_mib=used, total_mib=total,
                peak_mib=max(used, self.data["peak_mib"]),
                samples=self.data["samples"] + 1,
            )
        self.data["elapsed_seconds"] = monotonic() - self.started
        try:
            save_json(self.path, self.data)
        except OSError:
            pass

    def start(self):
        self.sample()
        self.thread.start()

    def collect(self):
        while not self.stop_event.wait(0.5):
            self.sample()

    def finish(self):
        if self.finished:
            return
        self.finished = True
        elapsed = monotonic() - self.started
        self.stop_event.set()
        self.thread.join()
        self.data.update(state="complete", elapsed_seconds=elapsed)
        try:
            save_json(self.path, self.data)
        except OSError:
            pass



def latest_checkpoint(result):
    clouds = (path for path in result.glob("model/point_cloud/iteration_*/point_cloud.ply")
              if path.parent.name.removeprefix("iteration_").isdigit())
    return max(clouds, key=lambda path: int(path.parent.name.split("_")[-1]), default=None)


def tail(path, limit=18000):
    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        count = min(stream.seek(0, os.SEEK_END), limit)
        stream.seek(-count, os.SEEK_END)
        return stream.read().decode(errors="replace")


def input_path(data, key, directory=False, optional=False):
    raw = str(data.get(key, "")).strip()
    if optional and not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute() or not (path.is_dir() if directory else path.is_file()):
        raise ValidationError(f"请填写可访问的绝对路径（{key}）")
    return path.resolve()


def number(data, key, minimum, maximum, integer=False):
    try:
        value = float(data.get(key, ""))
    except (ValueError, TypeError):
        raise ValidationError(f"{key} 需要填写数字") from None
    if not math.isfinite(value) or not minimum <= value <= maximum or (integer and not value.is_integer()):
        raise ValidationError(f"{key} 的范围为 {minimum} 至 {maximum}")
    return str(int(value) if integer else value)


def topic(data, key):
    value = str(data.get(key, "")).strip()
    if not re.fullmatch(r"/[A-Za-z_][A-Za-z_0-9]*(?:/[A-Za-z_][A-Za-z_0-9]*)*", value):
        raise ValidationError(f"请填写完整 ROS 2 话题名（{key}）")
    return value



def difix_available():
    return repair_available()


def desktop_env():
    """Use the logged-in local GNOME user's X11 environment for the native viewer."""
    env = os.environ.copy()
    if env.get("DISPLAY"):
        return env
    keys = {"DISPLAY", "XAUTHORITY", "XDG_RUNTIME_DIR", "WAYLAND_DISPLAY", "DBUS_SESSION_BUS_ADDRESS"}
    for path in Path("/proc").glob("[0-9]*"):
        try:
            if path.stat().st_uid != os.getuid() or (path / "comm").read_text().strip() != "gnome-shell":
                continue
            entries = (path / "environ").read_bytes().split(b"\0")
            settings = {}
            for entry in entries:
                name, _, value = entry.partition(b"=")
                key = name.decode(errors="ignore")
                if key in keys:
                    settings[key] = value.decode(errors="ignore")
            if settings.get("DISPLAY"):
                return {**env, **settings}
        except OSError:
            continue
    return None


def check_repair_mode(mode):
    if not isinstance(mode, str) or mode not in DIFIX_MODES:
        raise ValidationError("请选择整帧、选区或两种 Difix 修复")
    if not difix_available():
        raise ValidationError("本机缺少 Difix 运行环境或权重")


def pipeline_selection(data):
    try:
        return selection(data.get("preprocessing", "vggt"), data.get("reconstruction", "fastgs"),
                         data.get("repair", data.get("difix", "none")))
    except ValueError as error:
        raise ValidationError(str(error)) from error


def refinement_options(data):
    mode = data.get("mode", "selected")
    if mode not in ("full", "selected"):
        raise ValidationError("请选择整帧或选区修复")
    if not difix_available():
        raise ValidationError("本机缺少 Difix 运行环境或权重")
    steps = int(number({**{"steps": 600}, **data}, "steps", 3, 3000, integer=True))
    views = int(number({**{"views": 12}, **data}, "views", 2, 32, integer=True))
    return {"mode": mode, "steps": steps, "views": views}


def make_plan(data, folder):
    mode = data.get("mode")
    if not isinstance(mode, str) or mode not in MODES:
        raise ValidationError("请选择输入方式")
    if mode in {"bag", "record"} and not ROS_SETUP.is_file():
        raise ValidationError(f"未找到 ROS 2 启动脚本：{ROS_SETUP}")
    output = folder / "result"
    source = folder / "source"
    if mode == "record":
        image, info = topic(data, "imageTopic"), topic(data, "infoTopic")
        command = ROS_RUN + ["record", "--image", image, "--camera-info", info, "--output", folder / "bag"]
        return [("source", command)], folder / "bag"
    calibration = input_path(data, "calibration", optional=True)
    if calibration and calibration.suffix.lower() not in {".yaml", ".yml", ".json"}:
        raise ValidationError("标定文件需使用 YAML 或 JSON 格式")
    job_plan = []
    if mode == "bag":
        path = input_path(data, "bag", directory=True)
        if not (path / "metadata.yaml").is_file():
            raise ValidationError("录包目录中缺少 metadata.yaml")
        command = ROS_RUN + [
            "replay", "--bag", path, "--image", topic(data, "imageTopic"),
            "--camera-info", topic(data, "infoTopic"), "--start", number(data, "start", 0, 86400),
            "--duration", number(data, "duration", 0.2, 600), "--fps", number(data, "fps", 0.1, 60),
            "--output", source,
        ]
        if calibration:
            command += ["--calibration", calibration]
        selection = input_path(data, "selection", optional=True)
        if selection:
            command += ["--selection", selection]
        job_plan.append(("source", command))
    if mode == "video":
        path = input_path(data, "video")
        if not os.access(VGGT_PYTHON, os.X_OK):
            raise ValidationError(f"未找到 VGGT Python：{VGGT_PYTHON}。请按 SETUP.md 配置环境。")
        command = [
            VGGT_PYTHON, UI / "video_frames.py", "--video", path, "--output", source,
            "--start", number(data, "start", 0, 86400), "--duration", number(data, "duration", 0.2, 600),
            "--fps", number(data, "fps", 0.1, 60),
        ]
        job_plan.append(("source", command))
    if job_plan and data.get("sourceOnly") is True:
        return job_plan, source
    if mode == "images":
        images = input_path(data, "images", directory=True)
        timestamps = input_path(data, "timestamps")
    else:
        images, timestamps = source / "images", source / "timestamps.csv"
    long_edge = str(data.get("longEdge", "896"))
    if long_edge not in {"518", "896", "1280"}:
        raise ValidationError("请选择有效的重建分辨率")
    selected = pipeline_selection(data)
    matching = data.get("colmapMatching", "auto")
    if matching not in ("auto", "exhaustive", "sequential"):
        raise ValidationError("请选择有效的 COLMAP 特征匹配方式")
    command = [
        "dash", ROOT / "reconstruct_fastgs.sh", "--images", images, "--timestamps", timestamps,
        "--preprocessing", selected["preprocessing"], "--reconstruction", selected["reconstruction"],
        "--colmap-matching", matching,
        "--output", output, "--iterations", number(data, "iterations", 1, 1000000, integer=True),
        "--holdout-every", number(data, "holdout", 2, 1000000, integer=True),
        "--long-edge", long_edge, "--live-preview",
    ]
    if calibration and mode != "bag":
        command += ["--calibration", calibration]
    job_plan.append(("prepare", command))
    return job_plan, output


class Console:
    def __init__(self, runs):
        self.runs = runs
        runs.mkdir(parents=True, exist_ok=True)
        self.file_lock = (runs / ".lock").open("a")
        try:
            fcntl.flock(self.file_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("此任务目录已有操作台在运行") from None
        self.token = secrets.token_urlsafe(32)
        self.lock = Lock()
        self.process = None
        self.active = None
        self.repairing = None
        self.repairing_stage = None
        self.worker = None
        self.stop_requested = False
        self.archive_path = runs / "record-archive.json"
        self.archived = frozenset(read_json(self.archive_path).get("archived", []))

    def projects(self):
        projects = {}
        for acceptance in sorted(ROOT.glob("acceptance.*"), reverse=True):
            for key, name in SCENES.items():
                if key not in projects and (acceptance / key / "metrics.json").is_file():
                    folder = acceptance / key
                    projects[key] = (folder, folder, {"id": key, "title": name, "state": "complete",
                                                       "mode": "acceptance", "created": "2026-12-01"})
        for manifest in sorted(self.runs.glob("*/job.json"), reverse=True):
            data = read_json(manifest)
            folder = manifest.parent
            if data["state"] in {"running", "stopping"} and folder.name != self.active:
                data["state"] = "interrupted"
            projects[data["id"]] = (folder, folder / "result", data)
        if self.repairing and self.repairing in projects:
            folder, result, data = projects[self.repairing]
            projects[self.repairing] = (folder, result, {**data, "state": "running", "stage": self.repairing_stage})
        return projects

    def set_archived(self, identifier, archived):
        with self.lock:
            if identifier not in self.projects():
                raise ValidationError("找不到这条重建记录")
            if identifier == self.active:
                raise ValidationError("请先等任务完成或停止任务，再移出记录")
            updated = self.archived | {identifier} if archived else self.archived - {identifier}
            save_json(self.archive_path, {"archived": sorted(updated)})
            self.archived = updated

    def start(self, data):
        title = str(data.get("title", "")).strip()
        if not title or len(title) > 80:
            raise ValidationError("任务名称需要填写，最多 80 个字符")
        with self.lock:
            if self.active:
                raise ValidationError("当前已有任务运行，请先等待完成或结束该任务")
            now = datetime.now().astimezone()
            stamp = now
            folder = self.runs / stamp.strftime("%Y%m%d-%H%M%S")
            while folder.exists():
                stamp += timedelta(seconds=1)
                folder = self.runs / stamp.strftime("%Y%m%d-%H%M%S")
            identifier = folder.name
            plan, output = make_plan(data, folder)
            algorithms = pipeline_selection(data) if output.name == "result" else {}
            repair_mode = algorithms.get("repair", "none")
            options = refinement_options({
                "mode": data.get("refineMode", "selected"),
                "steps": data.get("refineSteps", 600), "views": data.get("refineViews", 12),
            }) if repair_mode == "difix3d" else {}
            folder.mkdir()
            job = {
                "id": identifier, "title": title, "mode": data["mode"], "state": "running",
                "created": now.isoformat(), "output": str(output), "stage": plan[0][0],
                "source_only": output.name in {"source", "bag"},
                "difix": repair_mode if repair_mode in IMAGE_REPAIR_MODES else "none",
                "algorithms": algorithms, "repair_options": options,
            }
            if data["mode"] == "record":
                job["image_topic"], job["info_topic"] = data["imageTopic"].strip(), data["infoTopic"].strip()
            save_json(folder / "job.json", job)
            self.active = identifier
            self.stop_requested = False
            self.worker = Thread(target=self.run, args=(folder, job, plan))
            self.worker.start()
        return identifier

    def launch_process(self, command, output):
        env = os.environ.copy()
        env.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
        self.process = subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        return self.process

    def run(self, folder, job, plan):
        log = folder / "console.log"
        gpu = None
        try:
            with log.open("w") as output:
                for stage, command in plan:
                    command = list(command)
                    if stage == "prepare" and job["mode"] == "bag":
                        replay = read_json(folder / "source/replay.json")
                        command += ["--calibration", folder / "source" / replay["calibration"]]
                    with self.lock:
                        if self.stop_requested:
                            break
                        job["stage"] = stage
                        save_json(folder / "job.json", job)
                        print(" ".join(str(arg) for arg in command), file=output, flush=True)
                        if stage == "prepare":
                            gpu = GpuMonitor(folder / "gpu_stats.json")
                            gpu.start()
                        running = self.launch_process(command, output)
                    code = running.wait()
                    if gpu and stage == "prepare":
                        gpu.finish()
                    with self.lock:
                        self.process = None
                        if self.stop_requested and job["mode"] != "record":
                            break
                    if code:
                        failure = read_json(folder / "result/failure.json") if stage == "prepare" else {}
                        if failure.get("stage") in STAGES:
                            job["stage"] = failure["stage"]
                        raise RuntimeError(failure.get("message") or f"命令退出码 {code}，详情见日志")
                    if job["mode"] == "record":
                        self.check_recording(folder, job)
                job["state"] = "cancelled" if self.stop_requested and job["mode"] != "record" else "complete"
                repair_mode = job.get("algorithms", {}).get("repair", job.get("difix", "none"))
                pipeline_path = folder / "result/pipeline.json"
                if job["state"] == "complete" and pipeline_path.is_file():
                    save_json(pipeline_path, {**read_json(pipeline_path), "repair": repair_mode,
                                             "repair_options": job.get("repair_options", {})})
                if job["state"] == "complete" and repair_mode != "none":
                    result = folder / "result"
                    job["stage"] = "difix3d" if repair_mode == "difix3d" else "difix"
                    save_json(folder / "job.json", {**job, "state": "running"})
                    if repair_mode == "difix3d":
                        refinement, command, status = self.prepare_refinement(result, **job["repair_options"])
                        status = self.refine_result(refinement, command, status)
                    else:
                        status = self.repair_result(result, repair_mode)
                    job["repair_state"] = status.get("state", "failed")
                    if status.get("error"):
                        job["error"] = "重建已完成；修复失败：" + status["error"]
        except Exception as error:
            job.update(state="failed", error=str(error))
        finally:
            if gpu:
                gpu.finish()
            with self.lock:
                if job["state"] == "complete" and job["mode"] == "record" and not (folder / "bag/metadata.yaml").is_file():
                    job.update(state="cancelled", error="录制进程尚未启动")
                self.active = self.process = None
                save_json(folder / "job.json", job)

    def start_repair(self, identifier, mode):
        check_repair_mode(mode)
        with self.lock:
            if self.active:
                raise ValidationError("请等当前任务结束后再运行 Difix")
            project = self.projects().get(identifier)
            if project is None or identifier in self.archived:
                raise ValidationError("请先在重建记录中选择一条已完成的结果")
            _, result, job = project
            if job["state"] != "complete" or not (result / "metrics.json").is_file():
                raise ValidationError("此记录还没有可供修复的留出渲染")
            self.active = self.repairing = identifier
            self.repairing_stage = "difix"
            self.stop_requested = False
            self.worker = Thread(target=self.repair_existing, args=(result, mode))
            self.worker.start()

    def repair_existing(self, result, mode):
        try:
            self.repair_result(result, mode)
        finally:
            with self.lock:
                self.active = self.process = self.repairing = self.repairing_stage = None

    def prepare_refinement(self, result, mode, views, steps):
        checkpoint = latest_checkpoint(result)
        if not checkpoint or not (result / "trajectory.json").is_file():
            raise ValidationError("此记录缺少高斯模型或相机位姿")
        parent = result / "difix3d"
        stamp = datetime.now().astimezone()
        folder = parent / stamp.strftime("%Y%m%d-%H%M%S")
        while folder.exists():
            stamp += timedelta(seconds=1)
            folder = parent / stamp.strftime("%Y%m%d-%H%M%S")
        command = refinement_command(result, folder, checkpoint, mode, views, steps)
        folder.mkdir(parents=True)
        state = {"run": folder.name, "state": "running", "mode": mode}
        save_json(parent / "state.json", state)
        return folder, command, state

    def start_refinement(self, identifier, params):
        options = refinement_options(params)
        with self.lock:
            if self.active:
                raise ValidationError("请等当前任务结束后再优化三维模型")
            project = self.projects().get(identifier)
            if project is None or identifier in self.archived:
                raise ValidationError("请先选择一条已完成的重建记录")
            _, result, job = project
            if job["state"] != "complete":
                raise ValidationError("请先完成重建任务")
            folder, command, state = self.prepare_refinement(result, **options)
            self.active = self.repairing = identifier
            self.repairing_stage = "difix3d"
            self.stop_requested = False
            self.worker = Thread(target=self.refine_existing, args=(folder, command, state))
            self.worker.start()

    def refine_existing(self, folder, command, state):
        try:
            self.refine_result(folder, command, state)
        finally:
            with self.lock:
                self.active = self.process = self.repairing = self.repairing_stage = None

    def refine_result(self, folder, command, state):
        try:
            with (folder / "refine.log").open("w") as output:
                with self.lock:
                    if self.stop_requested:
                        state["state"] = "cancelled"
                    else:
                        process = self.launch_process(command, output)
                if state["state"] != "cancelled":
                    code = process.wait()
                    if code and not self.stop_requested:
                        raise RuntimeError(f"Difix 三维优化退出码 {code}，详情见日志")
            if not self.stop_requested:
                report = read_json(folder / "report.json")
                if not report.get("model") or not (folder / report["model"]).is_file():
                    raise RuntimeError("优化任务未生成可用的高斯模型")
                save_json(folder.parent / "latest.json", {"run": folder.name})
                state["state"] = "complete"
        except Exception as error:
            state.update(state="failed", error=str(error))
        finally:
            with self.lock:
                if self.stop_requested and state["state"] != "complete":
                    state["state"] = "cancelled"
                self.process = None
                save_json(folder.parent / "state.json", state)
        return state

    def repair_result(self, result, mode):
        state = {"mode": mode, "state": "running"}
        folder = result / "difix"
        folder.mkdir(exist_ok=True)
        state_path = folder / "state.json"
        save_json(folder / "progress.json", {})
        save_json(state_path, state)
        try:
            with (result / "difix.log").open("w") as output:
                with self.lock:
                    if self.stop_requested:
                        state["state"] = "cancelled"
                        return state
                    command = image_repair_command(result, mode)
                    process = self.launch_process(command, output)
                code = process.wait()
                if code and not self.stop_requested:
                    raise RuntimeError(f"Difix 退出码 {code}，详情见 Difix 日志")
                state["state"] = "complete"
        except Exception as error:
            state.update(state="failed", error=str(error))
        finally:
            with self.lock:
                self.process = None
                if self.stop_requested:
                    state["state"] = "cancelled"
                save_json(state_path, state)
        return state

    def check_recording(self, folder, job):
        import yaml

        metadata = folder / "bag/metadata.yaml"
        if not metadata.is_file():
            raise RuntimeError("录制未生成 metadata.yaml，请检查发布节点和话题")
        bag = yaml.safe_load(metadata.read_text())["rosbag2_bagfile_information"]
        counts = {entry["topic_metadata"]["name"]: entry["message_count"]
                  for entry in bag["topics_with_message_count"]}
        images = counts.get(job["image_topic"], 0)
        infos = counts.get(job["info_topic"], 0)
        if not images:
            raise RuntimeError("录包没有收到图像，请检查图像话题和相机发布节点")
        job["recording"] = {"images": images, "camera_info": infos}
        if not infos:
            job["warning"] = "录包没有 CameraInfo，回放时需要提供标定文件。"

    def stop(self, identifier):
        with self.lock:
            if identifier != self.active:
                raise ValidationError("该任务没有运行")
            self.stop_requested = True
            if self.process and self.process.poll() is None:
                try:
                    os.killpg(self.process.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass

    def details(self, project):
        folder, result, job = project
        job = dict(job)
        job["path"] = str(result) if job["mode"] == "acceptance" else job["output"]
        job["metrics"] = read_json(result / "metrics.json")
        job["timings"] = read_json(result / "timings.json")
        job["pipeline"] = read_json(result / "pipeline.json")
        job["gpu_stats"] = read_json(folder / "gpu_stats.json")
        initial = read_json(result / "progress/initial.json")
        job["trajectory_final"] = (result / "trajectory.json").is_file()
        job["trajectory"] = read_json(result / "trajectory.json").get("cameras") or initial.get("cameras", [])
        manifest = read_json(result / "inputs.json")
        inputs = manifest.get("records", [])
        job["image_sizes"] = {
            "source": manifest.get("source_size"),
            "vggt": manifest.get("vggt_size", manifest.get("size")),
            "render": manifest.get("size"),
        }
        latest = read_json(result / "progress/training.json")
        job["live"] = {
            "inputs": [inputs[index]["image"] for index in range(0, len(inputs), max(1, len(inputs) // 6))][:6],
            "input_count": len(inputs),
            "camera": latest.get("camera") or initial.get("camera") or (inputs[len(inputs) // 2]["image"] if inputs else None),
            "initial": initial.get("point_count"),
            "total": latest.get("total"),
            "frames": latest.get("frames", []),
        }
        repair_status = read_json(result / "difix/state.json")
        if repair_status.get("state") == "running" and job["id"] != self.active:
            repair_status["state"] = "interrupted"
        job["repair"] = {
            **repair_status, **read_json(result / "difix/report.json"),
            "progress": read_json(result / "difix/progress.json"),
            "available": bool(job["metrics"].get("heldout_frames") and difix_available() and (result / "holdout/renders").is_dir()),
        }
        job["source"] = read_json(folder / "source/replay.json")
        job["preview"] = (result / "preview.jpg").is_file()
        stage = job.get("stage", "source")
        if stage == "prepare":
            stage = next((x for x in reversed(STAGES[2:]) if (result / (x + ".log")).exists()), "prepare")
        job["stage"] = stage
        if job["state"] == "failed" and stage == "vggt":
            failure = read_json(result / "failure.json")
            if failure.get("message"):
                job["error"] = failure["message"]
            else:
                partial = re.search(r"COLMAP registered (\d+)/(\d+) training views", tail(result / "vggt.log"))
                if partial:
                    count, total = partial.groups()
                    job["error"] = (f"COLMAP 相机注册不足：{count}/{total} 张训练图像成功注册。"
                                    "请增加采样帧率、画面重叠，或尝试 VGGT 初始化。")
        iteration = re.findall(r"Training progress:[^\n\r]*?\|\s*(\d+)/(\d+)", tail(result / "train.log"))
        job["iteration"] = list(map(int, iteration[-1])) if iteration else []
        checkpoint = latest_checkpoint(result)
        job["model"] = str(checkpoint.relative_to(result)) if checkpoint else None
        job["refinement"] = self.refinement_details(result, job, checkpoint)
        job["sibr_available"] = SIBR.is_file() and bool(desktop_env())
        return job

    def refinement_details(self, result, job, checkpoint):
        parent = result / "difix3d"
        state = read_json(parent / "state.json")
        progress = read_json(parent / state["run"] / "progress.json") if state.get("run") else {}
        if state.get("state") == "running" and job["id"] != self.active:
            state["state"] = "interrupted"
        latest = read_json(parent / "latest.json").get("run")
        report = read_json(parent / latest / "report.json") if latest else {}
        output = f"difix3d/{latest}" if report else None
        return {
            **state, "progress": progress, "report": report, "output": output,
            "available": bool(checkpoint and job["trajectory_final"] and difix_available() and
                              reconstruction_for(result) in RECONSTRUCTORS and
                              not RECONSTRUCTORS[reconstruction_for(result)].missing() and job["metrics"].get("heldout_frames")),
        }

    def open_viewer(self, project, refined=False):
        _, result, _ = project
        detail = self.details(project)
        if not detail["sibr_available"] or detail["state"] != "complete" or not detail["model"]:
            raise ValidationError("此任务没有可在本机桌面打开的 SIBR 模型")
        if refined:
            refinement = detail["refinement"]
            if not refinement["output"]:
                raise ValidationError("此任务还没有已导出的 Difix 三维模型")
            output = result / refinement["output"]
            cloud = output / refinement["report"]["model"]
            model = output / "model"
        else:
            cloud = result / detail["model"]
            model = result / "model"
        if not (model / "cameras.json").is_file() or not (model / "cfg_args").is_file():
            raise ValidationError("模型目录缺少 SIBR 需要的相机或训练配置")
        iteration = cloud.parent.name.removeprefix("iteration_")
        env = desktop_env()
        if not env:
            raise ValidationError("请先登录工控机本地图形桌面")
        command = ["/bin/bash", SIBR] if SIBR.suffix == ".sh" else [SIBR]
        with (result / "sibr-viewer.log").open("a") as output:
            process = subprocess.Popen(
                [*command, "-m", model, "-s", model, "--iteration", iteration],
                cwd=UI, env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        Thread(target=process.wait, daemon=True).start()

    def log(self, project, stage):
        folder, result, _ = project
        if stage not in STAGES:
            raise ValidationError("未知阶段")
        path = result / (stage + ".log")
        if stage == "difix3d":
            active = read_json(result / "difix3d/state.json").get("run")
            if active:
                path = result / "difix3d" / active / "refine.log"
        if not path.is_file():
            path = folder / "console.log"
        return "\n".join(tail(path).splitlines()[-26:])

    def asset(self, project, key):
        if not ASSET_RE.fullmatch(key):
            raise FileNotFoundError(key)
        folder, result, _ = project
        base = folder if key.startswith(("bag/", "source/")) else result
        path = (base / key).resolve()
        if not path.is_relative_to(base.resolve()) or not path.is_file():
            raise FileNotFoundError(key)
        return path


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if not self.valid_host():
            self.send_error(403)
            return
        request = urlsplit(self.path)
        route = unquote(request.path)
        state = self.server.console
        if route in STATIC:
            name, mime = STATIC[route]
            value = (UI / name).read_bytes()
            if name == "index.html":
                value = value.replace(b"__CONSOLE_TOKEN__", state.token.encode())
            self.send_bytes(value, mime)
            return
        if route == "/api/console-session":
            self.send_json({"token": state.token})
            return
        if route == "/api/algorithms":
            self.send_json(catalog())
            return
        projects = state.projects()
        if route == "/api/projects":
            archived = state.archived
            self.send_json({
                "projects": [item[2] for key, item in projects.items() if key not in archived],
                "archived": [item[2] for key, item in projects.items() if key in archived],
                "active": state.active,
            })
            return
        match = re.fullmatch(r"/api/projects/([^/]+)(?:/(logs|asset)(?:/(.+))?)?", route)
        if not match or match[1] not in projects:
            self.send_error(404)
            return
        project = projects[match[1]]
        try:
            if match[2] == "logs":
                stage = parse_qs(request.query).get("stage", ["train"])[0]
                self.send_json({"log": state.log(project, stage)})
            elif match[2] == "asset":
                path = state.asset(project, match[3] or "")
                mimes = {".png": "image/png", ".jpg": "image/jpeg", ".json": "application/json",
                         ".csv": "text/csv; charset=utf-8", ".yaml": "text/plain; charset=utf-8"}
                self.send_response(200)
                self.send_header("Content-Type", mimes.get(path.suffix, "application/octet-stream"))
                self.send_header("Content-Length", str(path.stat().st_size))
                if "download" in parse_qs(request.query):
                    self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
                self.end_headers()
                with path.open("rb") as stream:
                    shutil.copyfileobj(stream, self.wfile)
            else:
                self.send_json(state.details(project))
        except FileNotFoundError:
            self.send_error(404)
        except ValidationError as error:
            self.send_json({"error": str(error)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        state = self.server.console
        if not self.valid_host():
            self.send_error(403)
            return
        if not secrets.compare_digest(self.headers.get("X-Console-Token", ""), state.token):
            self.send_json({"error": "工作台的会话已更新，请刷新页面后重试。",
                            "code": "console_session_expired"}, 403)
            return
        try:
            if self.path == "/api/camera":
                from baha_link import camera
                return camera(self, self.read_payload())
            if self.path == "/api/jobs":
                self.send_json({"id": state.start(self.read_payload())}, 201)
                return
            archive = re.fullmatch(r"/api/projects/([0-9A-Za-z-]+)/archive", self.path)
            if archive:
                archived = self.read_payload().get("archived")
                if not isinstance(archived, bool):
                    raise ValidationError("记录状态无效")
                state.set_archived(archive[1], archived)
                self.send_json({"ok": True})
                return
            difix = re.fullmatch(r"/api/projects/([0-9A-Za-z-]+)/difix", self.path)
            if difix:
                state.start_repair(difix[1], self.read_payload().get("mode"))
                self.send_json({"ok": True}, 202)
                return
            refine = re.fullmatch(r"/api/projects/([0-9A-Za-z-]+)/difix3d", self.path)
            if refine:
                state.start_refinement(refine[1], self.read_payload())
                self.send_json({"ok": True}, 202)
                return
            stop = re.fullmatch(r"/api/jobs/([0-9A-Za-z-]+)/stop", self.path)
            if stop:
                state.stop(stop[1])
                self.send_json({"ok": True})
                return
            viewer = re.fullmatch(r"/api/projects/([0-9A-Za-z-]+)/(viewer|viewer-difix3d)", self.path)
            if viewer:
                project = state.projects().get(viewer[1])
                if project is None:
                    self.send_error(404)
                    return
                state.open_viewer(project, refined=viewer[2] == "viewer-difix3d")
                self.send_json({"ok": True})
                return
            self.send_error(404)
        except (ValidationError, json.JSONDecodeError) as error:
            self.send_json({"error": str(error)}, 400)

    def read_payload(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ValidationError("请求参数大小无效") from None
        if not 0 < size <= 32768:
            raise ValidationError("请求参数大小无效")
        data = json.loads(self.rfile.read(size))
        if not isinstance(data, dict):
            raise ValidationError("请求参数格式无效")
        return data

    def valid_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def log_message(self, fmt, *args):
        if len(args) > 1 and str(args[1]) >= "400":
            super().log_message(fmt, *args)

    def send_json(self, value, status=200):
        self.send_bytes(json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def send_bytes(self, value, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(value)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "dashboard-runs")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.console = Console(args.runs_dir.resolve())
        url = f"http://127.0.0.1:{server.server_port}"
        print(url, flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            if server.console.active:
                try:
                    server.console.stop(server.console.active)
                except ValidationError:
                    pass
            if server.console.worker:
                server.console.worker.join()


if __name__ == "__main__":
    main()
