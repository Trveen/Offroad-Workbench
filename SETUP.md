# 在另一台机器复现工作台

以下命令均在仓库根目录执行。系统使用 Ubuntu 24.04，重建需要支持 BF16 的 NVIDIA GPU 和 CUDA 驱动。原验收机器使用 RTX 4090。需要为 VGGT 和 FastGS 分别准备 Python 3.12 和 Python 3.10。编译 FastGS 扩展还需要 CUDA 11.8 Toolkit（含 `nvcc`）和与该 Toolkit 兼容的 C++ 编译器，例如 GCC 11。

## 下载源码与权重

```bash
mkdir -p .deps
git clone https://github.com/facebookresearch/vggt.git .deps/vggt
git -C .deps/vggt checkout --detach a288dd0f14786c93483e45524328726ab7b1b4ce
git clone https://github.com/fastgs/FastGS.git .deps/FastGS
git -C .deps/FastGS checkout --detach 44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f
git -C .deps/FastGS apply "$PWD/third_party/fastgs/sparse-adam.patch"

python3.12 -m venv .deps/vggt-env
.deps/vggt-env/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.9.1 torchvision==0.24.1
.deps/vggt-env/bin/python -m pip install \
  'numpy==1.26.4' 'Pillow==12.1.0' 'scipy==1.17.0' 'plyfile==1.1.3' \
  'opencv-python==4.11.0.86' 'einops==0.8.1' 'huggingface_hub==0.34.4' \
  'PyYAML==6.0.3' ./.deps/vggt
.deps/vggt-env/bin/hf download facebook/VGGT-1B model.pt \
  --revision 860abec7937da0a4c03c41d3c269c366e82abdf9 --local-dir .deps/models/VGGT-1B
```

## 安装 FastGS

先让 `CUDA_HOME` 指向 CUDA 11.8 Toolkit 的安装目录。如果机器用系统安装的 GCC 11，下面的 `CC` 和 `CXX` 即可使用。如果使用 Conda 的 CUDA 编译环境，填写该环境中对应的编译器路径。示例架构 `8.9` 对应 RTX 4090，请使用目标显卡的计算能力。

```bash
python3.10 -m venv .deps/fastgs-env
.deps/fastgs-env/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu118 \
  torch==2.4.1 torchvision==0.19.1
.deps/fastgs-env/bin/python -m pip install \
  'numpy==1.26.4' 'Pillow==11.1.0' 'scipy==1.15.3' 'plyfile==1.1.3' \
  'opencv-python==4.10.0.84' 'tqdm==4.67.3' 'websockets==16.0' setuptools wheel ninja
export CUDA_HOME=/usr/local/cuda-11.8
export CC=gcc-11 CXX=g++-11 TORCH_CUDA_ARCH_LIST=8.9
.deps/fastgs-env/bin/python -m pip install --no-build-isolation \
  ./.deps/FastGS/submodules/diff-gaussian-rasterization_fastgs \
  ./.deps/FastGS/submodules/fused-ssim ./.deps/FastGS/submodules/simple-knn
```

运行下列命令可以检查显卡、扩展和入口，无需训练。

```bash
.deps/vggt-env/bin/python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
.deps/fastgs-env/bin/python -c 'import torch, simple_knn._C, fused_ssim; from diff_gaussian_rasterization_fastgs import SparseGaussianAdam; assert torch.cuda.is_available()'
.deps/fastgs-env/bin/python train_fastgs.py --help
python3 reconstruction_ui/serve.py --open
```

用一段自己的 MP4 新建任务，填入视频的绝对路径。起始时间设为 0，时长设为 20 秒，采样帧率设为 1.5，每 5 帧留出一帧，训练 30000 步。确认任务导出了 PLY、轨迹 CSV 和预览图，再用页面中的留出视角对比检查结果。也可用 [命令行入口](OFFLINE_REPLAY.md) 传入图像和时间戳。历史场景使用该文档中列出的同批数据与参数。

## 选装 Difix、ROS 2 和 SIBR

Difix 整帧、选区修复和三维优化使用以下版本。新建任务时可选择修复模式，或者在已有结果中单独运行修复和三维优化。

```bash
git clone https://github.com/nv-tlabs/Difix3D.git .deps/Difix3D
git -C .deps/Difix3D checkout --detach c76edc595586e16732c91ddee82f3a6d83a8a9cc
.deps/fastgs-env/bin/python -m pip install \
  'diffusers==0.25.1' 'transformers==4.38.0' 'tokenizers==0.15.2' \
  'huggingface_hub==0.25.1' 'accelerate==0.30.1' 'peft==0.9.0'
.deps/vggt-env/bin/hf download nvidia/difix_ref \
  --revision d4830559772a5795c9d136302c5b197d6418d3fb --local-dir .deps/models/difix_ref
```

需要相机录制和 MCAP 回放时，按 [ROS 2 Jazzy 文档](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html) 安装 ROS 2，再安装 `ros-jazzy-rosbag2`、`ros-jazzy-rosbag2-storage-mcap`、`ros-jazzy-cv-bridge` 和 `python3-yaml`。启动工作台前可运行 `source /opt/ros/jazzy/setup.bash`，并按实际相机话题及所在域设置参数。详细命令见 [ROS 2 回放](OFFLINE_REPLAY.md#相机录制和回放)。

SIBR 在本机图形桌面启动。按 [3D Gaussian Splatting Viewer 说明](https://github.com/graphdeco-inria/gaussian-splatting#interactive-viewers) 安装后，将 `WORKBENCH_SIBR` 指向可执行的 `SIBR_gaussianViewer_app` 或对应的启动脚本。设置好再启动工作台。

## 使用已有环境

默认从仓库的 `.deps` 目录读取依赖。如已安装，可以在启动工作台或执行重建命令前按需覆盖以下变量，使用绝对路径。

| 环境变量 | 指向 |
| --- | --- |
| `WORKBENCH_DEPS` | 依赖根目录，默认 `.deps` |
| `WORKBENCH_VGGT_REPO` | VGGT 仓库 |
| `WORKBENCH_VGGT_WEIGHTS` | VGGT 的 `model.pt` |
| `WORKBENCH_VGGT_PYTHON` | VGGT 环境的 Python |
| `WORKBENCH_FASTGS_REPO` | FastGS 仓库 |
| `WORKBENCH_FASTGS_PYTHON` | FastGS 环境的 Python |
| `WORKBENCH_DIFIX_REPO` | Difix3D 仓库 |
| `WORKBENCH_DIFIX_WEIGHTS` | 含 `model_index.json` 的 Difix 权重目录 |
| `WORKBENCH_DIFIX_PYTHON` | Difix 环境的 Python，默认沿用 FastGS 环境 |
| `WORKBENCH_DIFIX_RUNTIME` | 单独安装的 Difix Python 包目录，通常可省略 |
| `WORKBENCH_ROS_SETUP` | ROS 2 的 `setup.bash`，默认使用 Jazzy 系统安装路径 |
| `WORKBENCH_SIBR` | SIBR 可执行文件或启动脚本 |
| `WORKBENCH_FRAME_ROOT` | 用于复现原始 30 帧基线的帧目录，内含 `manifest.json` |
