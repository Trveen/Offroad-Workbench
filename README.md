# Offroad Workbench

基于 VGGT、FastGS 和 Difix 的场景重建工作台。支持图像、视频和 ROS 2 录包输入，展示训练过程、渲染结果、相机轨迹与留出评测，也支持 Difix 图像修复及三维优化。

- [工作台说明](reconstruction_ui/README.md)
- [离线重建和 ROS 2 回放](OFFLINE_REPLAY.md)

## 本地环境

这个仓库提供工作台及流程脚本。完整重建依赖 CUDA 环境、VGGT 和 FastGS、VGGT 权重，以及原工作区的 VGGT 几何与 FastGS 计时训练适配脚本。当前脚本仍依赖原工作区布局，在另一台机器上部署时需先配置对应路径。ROS 2 Jazzy 用于相机录制和录包回放，SIBR 用于在桌面查看高斯模型。Difix 功能依赖本地 Difix 环境和参考模型权重。

## 第三方组件

第三方源码和模型分别按上游条款提供。请从各项目获取符合用途许可的版本。

- [VGGT 源码](https://github.com/facebookresearch/vggt)和[原版研究权重](https://huggingface.co/facebook/VGGT-1B)
- [FastGS](https://github.com/fastgs/FastGS)和[上游 3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- [Difix3D](https://github.com/nv-tlabs/Difix3D)和[参考模型](https://huggingface.co/nvidia/difix_ref)
