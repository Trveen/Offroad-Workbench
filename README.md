# Offroad-Workbench V1.1

Offroad-Workbench 是面向越野车辆的 Linux 桌面三维场景采集、重建与可视化软件，支持巴哈车载 EBP002 左 RGB 实时采集与选段，也可使用图像序列、视频和 ROS 2 录包开展离线重建。

V1.1 提供独立桌面窗口、可切换算法流水线及内置 Spark + Three.js 三维查看器。桌面版和浏览器共用本地后台服务，可在应用菜单启动、监控训练、查看新视角评价与原始/优化模型。

## Linux 桌面版

当前安装包为 **Offroad-Workbench V1.1（1.1.0-3）**，适用于 Ubuntu 22.04 / 24.04 桌面 Linux。

- [V1.1 发布与安装包](https://github.com/Trveen/Offroad-Workbench/releases)
- [安装、配置、升级与卸载说明](linux_package/packaging/README.Debian.md)
- [从源码构建 Debian 安装包](linux_package/README.md)

进入安装包所在目录，在终端执行：

```bash
sudo apt install ./offroad-workbench_1.1.0-3_all.deb
offroad-workbench --doctor
offroad-workbench
```

安装后可从系统应用菜单打开 **Offroad-Workbench**，也可直接在终端运行 `offroad-workbench`。软件采用 GTK/WebKit 桌面窗口，支持本机后台服务、浏览器访问、环境配置和历史任务管理。

GPU 重建所需的 NVIDIA/CUDA、算法仓库、Python 环境、模型权重、ROS 2 和采集驱动由各自计算环境提供。已有 IPC2 或车端计算环境可按安装说明配置复用。IPC2 已完成 V1.1 安装升级及历史模型查看功能验收，车端 V1.1 部署和实车复验尚待进行。

## 工作台文档

- [工作台说明](reconstruction_ui/README.md)
- [巴哈车端采集与本机部署](reconstruction_ui/BAHA.md)
- [从空目录安装及复现](SETUP.md)
- [离线重建和 ROS 2 回放](OFFLINE_REPLAY.md)

## V1.1 多算法重建

在新建任务时，可独立选择几何初始化、三维重建和修复算法。工作台会检查各自的运行环境，并保存实际使用的算法与参数。

| 模块 | 当前实现 |
|---|---|
| 预处理 | VGGT、COLMAP（CPU SfM） |
| 重建 | FastGS、IPC2 3DGS、FastGS + SDS-GS |
| 修复 | 不修复、Difix 整帧、Difix 选区、两者对比、Difix3D 三维优化 |

[模块接口、环境配置与验证说明](MODULAR_PIPELINE.md)。

完成重建后可使用内置 Spark + Three.js 三维模型查看器，支持原始/优化模型切换、同步视角对比、相机轨迹和截图。

## 从源码启动网页工作台

在 Linux 上进入仓库目录运行 `python3 reconstruction_ui/serve.py --open`，浏览器地址为 `http://127.0.0.1:8765`。界面服务使用系统 Python。运行重建前按 [SETUP.md](SETUP.md) 安装 GPU 环境和官方模型。VGGT 相机与点云导出脚本以及 FastGS 计时训练入口均随仓库提供。

用自己的 MP4、带时间戳的图像序列或 ROS 2 录包可以复现工作台流程。复现历史实验的指标需要同一批输入帧、时间戳和标定文件，按 [离线重建说明](OFFLINE_REPLAY.md) 获取并核对输入。

## 第三方组件

第三方源码和模型分别按上游条款提供。请从各项目获取符合用途许可的版本。

- [VGGT 源码](https://github.com/facebookresearch/vggt)和[原版研究权重](https://huggingface.co/facebook/VGGT-1B)
- [FastGS](https://github.com/fastgs/FastGS)和[上游 3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- [Difix3D](https://github.com/nv-tlabs/Difix3D)和[参考模型](https://huggingface.co/nvidia/difix_ref)

`third_party/fastgs` 内的计时训练脚本和兼容补丁保留了原始声明。对应条款见 [FastGS 许可](third_party/fastgs/LICENSE)和 [Gaussian Splatting 原始许可](third_party/fastgs/LICENSE_ORIGINAL.md)。
