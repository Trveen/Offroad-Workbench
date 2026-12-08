# VGGT + FastGS 离线重建与 ROS 2 回放

## 输入与留出视角

图像与时间戳使用 CSV 对应。表头为 `filename,timestamp_ns`，可追加 `sha256`。文件名相对于图像目录，时间戳以纳秒为单位。不同图像使用唯一时间戳。

```sh
job="$PWD"
dash "$job/reconstruct_fastgs.sh" \
  --images /path/to/images --timestamps /path/to/timestamps.csv \
  --calibration /path/to/calibration.yaml --output /data/new-reconstruction
```

`--calibration` 可省略。提供时用相机内参与畸变参数对两组图像做同样的去畸变。用 `--long-edge 518|896|1280` 选择 FastGS、渲染和留出评测的长边上限，命令行默认 518。图像按源比例缩放。VGGT 用较小的训练图像估计相机并初始化点云，导出时把内参换算到重建尺寸。默认每五张留出一张，保留起止帧用于建立相机轨迹。留出相机的旋转、中心和焦距由两侧训练相机按采集时间插值。留出 PSNR 包含相机插值误差，适合检查此流程的新视角效果。

默认 FastGS 训练 30,000 步，也可以传 `--iterations`。输出目录须为新目录。模型位于 `model/point_cloud/`，训练视角图片位于 `model/train/`，留出帧与渲染位于 `holdout/`。相机轨迹为 `trajectory.csv` 和 `trajectory.json`，位移是 VGGT 相对尺度。并排预览为 `preview.jpg`，数据划分、耗时和指标分别保存在 `inputs.json`、`holdout.json`、`timings.json` 和 `metrics.json`。

直接运行 `reconstruct_fastgs.sh` 时会从 `WORKBENCH_FRAME_ROOT` 读取含有 `manifest.json` 的历史帧目录，选取白天急转弯的 1.5 fps、30 张图像。省略输出路径时写入 `runs/fastgs/YYYYMMDD-HHMMSS`。

## 相机录制和回放

源电脑需发布图像和 `sensor_msgs/msg/CameraInfo`，并填充图像的采集时间戳 `header.stamp`。用相机驱动实际发布的话题替换下例。

```sh
source /opt/ros/jazzy/setup.bash
job="$PWD"
/usr/bin/python3 "$job/ros_camera.py" record \
  --image /visible/image_raw/compressed --camera-info /visible/camera_info \
  --output /data/new-camera-bag
```

录制完成后用 Ctrl+C 正常关闭录包。服务器用 `rosbag2 play` 在独立 DDS 域回放，采集节点读取原始消息的 `header.stamp`，按时间采样，并导出训练入口所需的 CSV。支持 `sensor_msgs/msg/Image` 和 JPEG/PNG 类型的 `CompressedImage`。

```sh
/usr/bin/python3 "$job/ros_camera.py" replay \
  --bag /data/new-camera-bag --image /visible/image_raw/compressed \
  --camera-info /visible/camera_info --start 0 --duration 20 --fps 1.5 \
  --output /data/new-replay

dash "$job/reconstruct_fastgs.sh" \
  --images /data/new-replay/images --timestamps /data/new-replay/timestamps.csv \
  --calibration /data/new-replay/calibration.json --output /data/new-reconstruction
```

旧录包若没有 CameraInfo，给回放命令加 `--calibration /path/to/calibration.yaml`，重建时使用回放目录中的 `calibration.yaml`。如果 CameraInfo 在选定回放区间内发布，工具会保存消息以及提取后的内参、畸变参数。相同录包的固定抽帧复核可传 `--selection CSV`，使用采集时间戳与图像 SHA-256 验证选中帧。

## 历史三段验收

向数据维护者获取每段的 30 张源图、对应时间戳 CSV 和原始标定 JSON。可用场景名 `01-daylight-tight-turn`、`02-sunset-puddle-turn` 和 `03-daylight-tree-bend-return` 对照数据包。白天急转弯和黄昏积水使用 MCAP 消息头中的采集时间。白天弯道采用归档中的接收时间。

对每段按上面的图像序列命令运行，附上 `--acceptance-20261201 --holdout-every 5 --iterations 30000`。这个选项还原当时的 518 × 294 双三次缩放。原验收每段 25 张训练图、5 张留出图。用 `timings.json` 和 `metrics.json` 核对耗时与留出平均 PSNR。原机器的记录如下。训练时间随硬件变化，重复运行的最终 PLY 也可能不同。

| 场景 | 重建总耗时 | FastGS 训练 | 留出平均 PSNR |
| --- | ---: | ---: | ---: |
| 白天急转弯 | 73.45 秒 | 56.88 秒 | 16.91 dB |
| 黄昏积水 | 65.69 秒 | 51.32 秒 | 19.21 dB |
| 白天弯道 | 71.07 秒 | 56.51 秒 | 17.09 dB |
