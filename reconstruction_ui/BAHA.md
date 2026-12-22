# 巴哈车载四目相机接入（2026-12-19）

本模式订阅 EBP002 左目 RGB 的 ROS 2 压缩图像 `/stereo/rgb_left/compressed`。在车载工控机 Ubuntu 22.04、ROS 2 Humble、RTX 3090 上已验证本地原分辨率 1280×960 JPEG 预览、录制、回放、选段导入重建、GPU 显存监控及 SIBR 显示。原始 ROS JPEG 和消息时间戳保存在工控机 `~/baha_recordings`。时间戳为驱动发布时生成，尚未完成整车硬件曝光同步验证。

## 本机采集

车端需已安装 ROS 2 Humble、Cyclone DDS、系统 Python OpenCV 和 OFFEMMA 四目驱动。默认 `eno1` 的相机侧地址为 192.168.157.53/24，相机地址为 192.168.157.44。采集服务监听本机 127.0.0.1:18765，连续 JPEG 预览监听 127.0.0.1:18766。

1. 在仓库根目录运行 `bash workbench.sh`，浏览器打开 http://127.0.0.1:8765。
2. 点击「车载采集」和「重新连接车端」，按需启动采集。也可在独立终端运行 `bash camera.sh` 后再打开工作台。
3. 开始录制，完成后停止。选择录像，设置起点、终点及抽帧率，点击「导入选段并配置重建」。
4. 确认参数后运行重建。默认 3000 次迭代、长边 518；可切换至 896 或 1280。

如果网页提示缺少相机子网，检查实际 NetworkManager 配置和物理链路；不要同时运行厂商采集程序。手动 `camera.sh` 可在检查网线后提示配置临时地址。关闭采集弹窗不会停止录像。

选段要求 12 至 600 帧、最长 600 秒、抽帧率 0.1 至 10 FPS。导入任务存放在 `dashboard-runs/camera-clips`，包含 images、timestamps.csv、selection.json。也可在工控机浏览器打开 http://127.0.0.1:18765/ 独立录制并导出 ZIP。

## 复用 12 月 19 日车端已有计算环境

当前仓库继续使用 [SETUP.md](../SETUP.md) 中的可配置依赖路径。如果将本仓库单独放到车端，可在启动前将环境变量设为已经部署的路径。示例：

```bash
vehicle_root="$HOME/baha-local-v1"
export WORKBENCH_VGGT_REPO="$vehicle_root/algorithms/vggt/repositories/vggt"
export WORKBENCH_VGGT_WEIGHTS="$vehicle_root/algorithms/vggt/checkpoints/model.pt"
export WORKBENCH_VGGT_PYTHON="$vehicle_root/algorithms/vggt/environment/bin/python"
export WORKBENCH_FASTGS_REPO="$vehicle_root/algorithms/fastgs/repositories/FastGS"
export WORKBENCH_FASTGS_PYTHON="$WORKBENCH_VGGT_PYTHON"
export WORKBENCH_ROS_SETUP="/opt/ros/humble/setup.bash"
export WORKBENCH_DIFIX_REPO="$vehicle_root/experiments/offroad_vggt_sds/repair.difix_ref/upstream-difix"
export WORKBENCH_DIFIX_RUNTIME="$vehicle_root/experiments/offroad_vggt_sds/repair.difix_ref/runtime"
export WORKBENCH_DIFIX_WEIGHTS="$vehicle_root/experiments/offroad_vggt_sds/repair.difix_ref/weights"
export WORKBENCH_DIFIX_PYTHON="$WORKBENCH_VGGT_PYTHON"
export WORKBENCH_SIBR="$vehicle_root/tools/sibr/run-gaussian.sh"
bash workbench.sh
```

该配置用于复用已有依赖。车端旧部署目录保留完整的原始版本。新仓库汇入已验证的采集与界面更新，同时继续使用仓库原有可复现重建入口；迁移后应使用同一组数据复核重建质量与耗时。
