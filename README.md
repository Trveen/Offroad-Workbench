# Offroad Workbench V1.1

基于 VGGT、FastGS 和 Difix 的场景重建工作台，包含巴哈车载 EBP002 左 RGB 实时采集与选段功能。支持图像、视频和 ROS 2 录包输入，展示训练过程、渲染结果、相机轨迹与留出评测，也支持 Difix 图像修复及三维优化。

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

## 启动工作台

在 Linux 上进入仓库目录运行 `python3 reconstruction_ui/serve.py --open`，浏览器地址为 `http://127.0.0.1:8765`。界面服务使用系统 Python。运行重建前按 [SETUP.md](SETUP.md) 安装 GPU 环境和官方模型。VGGT 相机与点云导出脚本以及 FastGS 计时训练入口均随仓库提供。

用自己的 MP4、带时间戳的图像序列或 ROS 2 录包可以复现工作台流程。复现历史实验的指标需要同一批输入帧、时间戳和标定文件，按 [离线重建说明](OFFLINE_REPLAY.md) 获取并核对输入。

## 第三方组件

第三方源码和模型分别按上游条款提供。请从各项目获取符合用途许可的版本。

- [VGGT 源码](https://github.com/facebookresearch/vggt)和[原版研究权重](https://huggingface.co/facebook/VGGT-1B)
- [FastGS](https://github.com/fastgs/FastGS)和[上游 3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- [Difix3D](https://github.com/nv-tlabs/Difix3D)和[参考模型](https://huggingface.co/nvidia/difix_ref)

`third_party/fastgs` 内的计时训练脚本和兼容补丁保留了原始声明。对应条款见 [FastGS 许可](third_party/fastgs/LICENSE)和 [Gaussian Splatting 原始许可](third_party/fastgs/LICENSE_ORIGINAL.md)。
