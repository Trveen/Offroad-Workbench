#!/usr/bin/env bash
# Run on the vehicle in a dedicated local terminal, independent of SSH.
set -e
here=$(cd "$(dirname "$0")" && pwd)
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=30 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
base="$HOME/OFFEMMA/offemma/onboard"
cfg="$base/config/cyclonedds_m3.xml"
if [[ -f "$cfg" ]]; then export CYCLONEDDS_URI="file://$cfg"; fi
if ! ip route get 192.168.157.44 | grep -Eq 'dev eno1 .*src 192.168.157.53( |$)'; then
    echo "四目相机路由不符。若 eno1 缺少相机地址，请执行 sudo ip addr add 192.168.157.53/24 dev eno1 后重试。"
    exit 1
fi
if [[ -n "$(ss -Hlt 'sport = :18765')" ]]; then echo '18765 已有服务，请勿重复启动'; exit 1; fi
python3 -c 'import cv2, numpy, rclpy, sensor_msgs.msg'
driver="$base/scripts/stereo_to_topic.py"
if pgrep -f '[s]tereo_to_topic.py' >/dev/null; then
    echo '复用现有四目驱动，请确认其 ROS_DOMAIN_ID=30'
elif ss -Hnt | grep -Eq '192\.168\.157\.44:(8100|8200|8300)\b'; then
    echo '其他程序正在连接相机，请先结束该采集程序。'
    exit 1
else
    [[ -f "$driver" ]] || { echo "缺少 $driver"; exit 1; }
    echo '启动 OFFEMMA 四目驱动，将请求相机标定图像模式'
    python3 -u "$driver" &
    pid=$!
    trap 'kill "$pid" 2>/dev/null || true' EXIT
fi
if ! ss -Hlt "sport = :18766" | grep -q .; then
    python3 -u "$here/baha_stream.py" &
    video_pid=$!
    trap 'kill "$video_pid" 2>/dev/null || true; if [[ -n "${pid:-}" ]]; then kill "$pid" 2>/dev/null || true; fi' EXIT
fi
python3 -u "$here/baha_camera.py"
