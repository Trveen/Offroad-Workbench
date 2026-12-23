#!/bin/bash
set -e
base_dir=$(cd "$(dirname "$0")" && pwd)
state_dir="${WORKBENCH_STATE_DIR:-$base_dir}"
mkdir -p "$state_dir"
exec 9>"$state_dir/.camera-start.lock"
flock -n 9 || { echo "四目采集服务已经在启动或运行"; exit 0; }
cd "$base_dir/reconstruction_ui"
export PATH=/usr/bin:/bin:/usr/local/bin
if ss -Hlt 'sport = :18765' | grep -q .; then
 echo "本机采集服务已启动，直接打开工作台即可"; exit 0
fi
if ! ip -4 -o addr show eno1 | grep -Fq ' inet 192.168.157.53/24 '; then
 grep -qx 1 /sys/class/net/eno1/carrier || { echo "检查 eno1 网线及交换机"; exit 1; }
 if [[ "${BAHA_WEB_START:-0}" == 1 ]]; then
  echo "eno1 缺少四目相机地址 192.168.157.53/24，请检查车载网卡的持久配置"
  exit 1
 fi
 sudo ip addr add 192.168.157.53/24 dev eno1
fi
exec bash start_baha_car.sh
