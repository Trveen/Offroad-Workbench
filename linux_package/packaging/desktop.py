#!/usr/bin/env python3
"""Local service launcher for the Offroad-Workbench Linux desktop package."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler
import webbrowser

VERSION = "1.1.0"
APP_ROOT = Path(__file__).resolve().parent / "app"
SERVER = APP_ROOT / "reconstruction_ui/serve.py"
HOME = Path.home()
DATA = Path(os.environ.get("XDG_DATA_HOME", HOME / ".local/share")) / "offroad-workbench"
STATE = Path(os.environ.get("XDG_STATE_HOME", HOME / ".local/state")) / "offroad-workbench"
CONFIG = Path(os.environ.get("XDG_CONFIG_HOME", HOME / ".config")) / "offroad-workbench"
ENV_FILE = CONFIG / "environment.conf"
INSTANCE = STATE / "service.json"
LOG = STATE / "workbench.log"
OPENER = build_opener(ProxyHandler({}))

PATH_KEYS = {
    "WORKBENCH_DEPS", "WORKBENCH_VGGT_REPO", "WORKBENCH_VGGT_WEIGHTS",
    "WORKBENCH_VGGT_PYTHON", "WORKBENCH_FASTGS_REPO", "WORKBENCH_FASTGS_PYTHON",
    "WORKBENCH_DIFIX_REPO", "WORKBENCH_DIFIX_RUNTIME", "WORKBENCH_DIFIX_WEIGHTS",
    "WORKBENCH_DIFIX_PYTHON", "WORKBENCH_ROS_SETUP", "WORKBENCH_SIBR",
    "WORKBENCH_FRAME_ROOT", "WORKBENCH_RUNS_DIR", "WORKBENCH_COLMAP_PYTHON",
    "WORKBENCH_THREEDGS_REPO", "WORKBENCH_THREEDGS_PYTHON", "WORKBENCH_SDS_REPO",
    "WORKBENCH_SDS_PYTHON", "WORKBENCH_SDS_MAP", "WORKBENCH_SDS_WEIGHTS",
}


def prepare_directories():
    for directory in (DATA, STATE, CONFIG, DATA / "deps"):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with ENV_FILE.open("x") as stream:
            stream.write("""# Offroad-Workbench V1.1
# Set one absolute path per line. Shell commands are not evaluated.
# Existing BAHA / IPC2 installations are detected automatically when available.
# Explicit values here override auto-detection. Process environment has priority.
# WORKBENCH_DEPS=/path/to/dependencies
# WORKBENCH_VGGT_REPO=/path/to/vggt
# WORKBENCH_VGGT_WEIGHTS=/path/to/model.pt
# WORKBENCH_VGGT_PYTHON=/path/to/vggt-env/bin/python
# WORKBENCH_FASTGS_REPO=/path/to/FastGS
# WORKBENCH_FASTGS_PYTHON=/path/to/fastgs-env/bin/python
# WORKBENCH_COLMAP_PYTHON=/path/to/python-with-pycolmap
# WORKBENCH_THREEDGS_REPO=/path/to/3dgs
# WORKBENCH_THREEDGS_PYTHON=/path/to/3dgs-env/bin/python
# WORKBENCH_SDS_REPO=/path/to/SDS-GS/FastGS
# WORKBENCH_SDS_PYTHON=/path/to/sds-env/bin/python
# WORKBENCH_SDS_MAP=/path/to/MambaVision/map.py
# WORKBENCH_SDS_WEIGHTS=/path/to/mambavision_tiny_1k.pth.tar
# WORKBENCH_DIFIX_REPO=/path/to/Difix3D
# WORKBENCH_DIFIX_RUNTIME=/path/to/runtime
# WORKBENCH_DIFIX_WEIGHTS=/path/to/difix_ref
# WORKBENCH_DIFIX_PYTHON=/path/to/python
# WORKBENCH_ROS_SETUP=/opt/ros/humble/setup.bash
# WORKBENCH_SIBR=/path/to/SIBR_gaussianViewer_app
# WORKBENCH_RUNS_DIR=/path/to/dashboard-runs
""")
    except FileExistsError:
        pass


def existing_environment():
    """Reuse known installations, only for paths that actually exist."""
    vehicle = HOME / "baha-local-v1"
    ipc = Path("/data/3DGS_Workspace")
    if (vehicle / "algorithms/vggt/environment/bin/python").is_file():
        root = vehicle
        fastgs_python = root / "algorithms/vggt/environment/bin/python"
        sibr = root / "tools/sibr/run-gaussian.sh"
        ros = Path("/opt/ros/humble/setup.bash")
    elif (ipc / "algorithms/vggt/environment/bin/python").is_file():
        root = ipc
        fastgs_python = HOME / "ipc2-envs/mamgs/bin/python"
        sibr = HOME / "sibr-reinstall/2026-11-04/run-gaussian.sh"
        ros = Path("/opt/ros/jazzy/setup.bash")
    else:
        setup = Path("/opt/ros/humble/setup.bash")
        return {"WORKBENCH_ROS_SETUP": str(setup)} if setup.is_file() else {}

    difix = root / "experiments/offroad_vggt_sds/repair.difix_ref"
    paths = {
        "WORKBENCH_VGGT_REPO": root / "algorithms/vggt/repositories/vggt",
        "WORKBENCH_VGGT_WEIGHTS": root / "algorithms/vggt/checkpoints/model.pt",
        "WORKBENCH_VGGT_PYTHON": root / "algorithms/vggt/environment/bin/python",
        "WORKBENCH_FASTGS_REPO": root / "algorithms/fastgs/repositories/FastGS",
        "WORKBENCH_FASTGS_PYTHON": fastgs_python,
        "WORKBENCH_DIFIX_REPO": difix / "upstream-difix",
        "WORKBENCH_DIFIX_RUNTIME": difix / "runtime",
        "WORKBENCH_DIFIX_WEIGHTS": difix / "weights",
        "WORKBENCH_DIFIX_PYTHON": fastgs_python,
        "WORKBENCH_SIBR": sibr,
        "WORKBENCH_ROS_SETUP": ros,
    }
    return {name: str(path) for name, path in paths.items() if path.exists()}


def service_environment():
    settings = existing_environment()
    for number, raw in enumerate(ENV_FILE.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, value = line.partition("=")
        name = name.strip()
        if not separator or name not in PATH_KEYS or not value.strip():
            raise ValueError(f"配置文件第 {number} 行无效：{ENV_FILE}")
        value = value.strip()
        if len(value) > 1 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        settings[name] = os.path.expandvars(os.path.expanduser(value))
    settings.update(os.environ)
    settings.setdefault("WORKBENCH_DEPS", str(DATA / "deps"))
    settings.setdefault("WORKBENCH_FRAME_ROOT", str(DATA / "frames_3dgs"))
    settings.setdefault("WORKBENCH_RUNS_DIR", str(DATA / "dashboard-runs"))
    settings["WORKBENCH_STATE_DIR"] = str(STATE)
    settings["PYTHONDONTWRITEBYTECODE"] = "1"
    return settings


def proc_start(pid):
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        return fields[19]
    except (OSError, IndexError):
        return None


def alive(record):
    try:
        pid = int(record["pid"])
        started = record["started"]
        arguments = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
        return started == proc_start(pid) and os.fsencode(SERVER) in arguments
    except (OSError, ValueError, TypeError, KeyError):
        return False


def load_instance():
    try:
        record = json.loads(INSTANCE.read_text())
        if isinstance(record, dict) and alive(record):
            return record
    except (OSError, ValueError):
        pass
    return None


def projects(url):
    with OPENER.open(url + "/api/projects", timeout=2) as result:
        return json.load(result)


def start_service(port=0):
    with (STATE / "service.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        running = load_instance()
        if running:
            if port and not running["url"].endswith(f":{port}"):
                raise RuntimeError(f"后台服务正在 {running['url']} 运行。先停止服务再更换端口。")
            try:
                projects(running["url"])
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"后台服务尚未响应。日志：{LOG}") from exc
            return running

        env = service_environment()
        runs = Path(env["WORKBENCH_RUNS_DIR"]).expanduser().absolute()
        runs.mkdir(mode=0o700, parents=True, exist_ok=True)
        with LOG.open("wb") as output:
            process = subprocess.Popen(
                [sys.executable, str(SERVER), "--port", str(port), "--runs-dir", str(runs)],
                cwd=APP_ROOT, env=env, stdin=subprocess.DEVNULL,
                stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
            )
        try:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"后台服务启动失败。日志：{LOG}")
                match = re.search(r"^http://127\.0\.0\.1:(\d+)$", LOG.read_text(errors="replace"), re.M)
                if match:
                    url = match.group(0)
                    try:
                        projects(url)
                    except (OSError, ValueError):
                        pass
                    else:
                        record = {"pid": process.pid, "started": proc_start(process.pid), "url": url}
                        temporary = INSTANCE.with_suffix(".tmp")
                        temporary.write_text(json.dumps(record) + "\n")
                        temporary.replace(INSTANCE)
                        return record
                time.sleep(0.15)
            raise RuntimeError(f"等待后台服务超时。日志：{LOG}")
        except BaseException:
            if process.poll() is None:
                process.terminate()
            raise


def stop_service():
    with (STATE / "service.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = load_instance()
        if record is None:
            return "后台服务未运行。"
        try:
            state = projects(record["url"])
        except (OSError, ValueError):
            state = {}
        if state.get("active") or any(
                item.get("state") in {"running", "stopping"}
                for item in state.get("projects", []) if isinstance(item, dict)):
            raise RuntimeError("有重建任务正在运行。请等待任务完成或在工作台中停止任务。")
        os.kill(record["pid"], signal.SIGTERM)
        deadline = time.monotonic() + 10
        while alive(record) and time.monotonic() < deadline:
            time.sleep(0.1)
        if alive(record):
            raise RuntimeError(f"后台服务仍在完成退出操作。日志：{LOG}")
        INSTANCE.unlink(missing_ok=True)
        return "后台服务已停止。"


def doctor():
    env = service_environment()
    code = """from workbench_config import *
checks = [('VGGT Python',VGGT_PYTHON),('VGGT 源码',VGGT_REPO),('VGGT 权重',VGGT_WEIGHTS),
          ('FastGS Python',FASTGS_PYTHON),('FastGS 源码',FASTGS_REPO),
          ('Difix 权重',DIFIX_WEIGHTS/'model_index.json'),('ROS 2',ROS_SETUP),('SIBR',SIBR)]
for name,path in checks:
    print(f'{name}: {"已找到" if path.exists() else "待配置"}  {path}')
from pipeline_algorithms import catalog
for stage, algorithms in catalog().items():
    for item in algorithms:
        print(f'{stage} / {item["name"]}: {"可选" if item["available"] else "待配置"}')
        for path in item["missing"]:
            print(f'  {path}')
"""
    subprocess.run([sys.executable, "-c", code], cwd=APP_ROOT, env=env, check=True)
    print(f"配置文件：{ENV_FILE}\n任务目录：{env['WORKBENCH_RUNS_DIR']}\n服务日志：{LOG}")


def main():
    parser = argparse.ArgumentParser(description="Offroad-Workbench V1.1 Linux")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--browser", action="store_true", help="在默认浏览器打开")
    mode.add_argument("--start", action="store_true", help="仅启动本地后台服务")
    mode.add_argument("--status", action="store_true", help="查询后台服务")
    mode.add_argument("--stop", action="store_true", help="停止已空闲的后台服务")
    mode.add_argument("--doctor", action="store_true", help="检查已配置的算法依赖路径")
    mode.add_argument("--camera", action="store_true", help="手动启动巴哈四目采集")
    parser.add_argument("--port", type=int, default=0, help="本地服务端口，默认自动选择")
    parser.add_argument("--version", action="version", version=f"Offroad-Workbench {VERSION}")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("端口必须在 0 至 65535 之间")
    os.umask(0o077)
    prepare_directories()
    try:
        if args.doctor:
            doctor()
            return 0
        if args.status:
            running = load_instance()
            if running:
                try:
                    projects(running["url"])
                    print(f"后台服务运行中：{running['url']}")
                    return 0
                except (OSError, ValueError):
                    print(f"后台服务未响应：{running['url']}\n日志：{LOG}")
            else:
                print("后台服务未运行。")
            return 1
        if args.stop:
            print(stop_service())
            return 0
        if args.camera:
            os.execvpe("/bin/bash", ["/bin/bash", str(APP_ROOT / "camera.sh")], service_environment())
        running = start_service(args.port)
        print(running["url"], flush=True)
        if args.start:
            return 0
        if args.browser:
            webbrowser.open(running["url"])
            return 0
        from desktop_ui import run_window
        return run_window(running["url"], DATA, ENV_FILE, stop_service)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Offroad-Workbench: {exc}", file=sys.stderr)
        if not any((args.start, args.status, args.stop, args.doctor, args.camera, args.browser)):
            try:
                from desktop_ui import show_error
                show_error(str(exc))
            except (ImportError, RuntimeError):
                pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
