# V1.1 模块化重建

## 算法选择

预处理、重建和修复在新建任务中分别选择。图像采集、数据输入、留出帧划分、任务管理、轨迹与质量评价仍由工作台统一管理。

| 阶段 | ID | 运行方式 |
|---|---|---|
| 预处理 | vggt | VGGT 相机与点云预测 |
| 预处理 | colmap | pycolmap CPU 特征匹配与增量 SfM |
| 重建 | fastgs | 仓库现有计时 FastGS 入口 |
| 重建 | 3dgs | IPC2 已有 3DGS 仓库，以全图等权训练 |
| 重建 | sds-gs | IPC2 FastGS + SDS-GS，MambaVision 热力图和显著性加权 |
| 修复 | none | 关闭 |
| 修复 | full、selected、both | Difix 整帧、局部或同时生成 |
| 修复 | difix3d | 修复中间伪视角并优化三维高斯模型 |

COLMAP 使用已准备的训练图像，估计单一 PINHOLE 模型。相机主点固定于图像中心，以满足现有高斯渲染接口。对于纹理不足、相邻画面重叠不足或镜头畸变明显的输入，COLMAP 可能无法注册全部训练视角。标准注册不完整时，工作台自动以更密集的 SIFT 特征、引导匹配和稳健的初始化参数重试，保留原始抽帧及训练/留出集。两次均失败时报告具体注册数量和未注册文件，可提高采样率或改用 VGGT。SDS-GS 只生成训练图像的热力图。

## 模块接口

- `pipeline_algorithms.py` 注册各阶段的算法编号、说明、Python/源码/权重及可用性检查。网页读取 `GET /api/algorithms`。
- `pipeline_preprocess.py` 读取图像和时间戳、预处理、划分训练和留出集，输出 `inputs.json`、`holdout.json`、训练图像、初始化相机 `cameras.npz` 和 `points.ply`，并生成 COLMAP 格式的 `scene/sparse/0`。
- `pipeline_reconstruction.py` 根据重建算法调度训练和渲染，输出标准 `model/point_cloud/iteration_N/point_cloud.ply`、训练预览及最终训练渲染。SDS-GS 另输出 `scene/heatmap_new`。
- `gaussian_backend.py` 使用各算法自身的渲染器加载模型，供留出视角评测和三维优化复用。轨迹插值在初始化算法环境内计算，3DGS 与 FastGS 渲染在各自的 GPU 环境执行。
- `pipeline_repair.py` 负责 Difix 与 Difix3D 适配。Difix3D 将伪视角渲染、扩散修复和三维优化分别运行在重建环境及 Difix 环境中。
- `offline_fastgs.py` 保留旧命令行入口，负责串联预处理与重建阶段。网页端可继续接续修复阶段。

每个新任务保存 `job.json` 与 `result/pipeline.json`，包含所选算法及重建参数。在同一次评价中，留出图像不参与几何初始化、热力图生成、训练或修复参考图选取。留出位姿由训练相机插值得到，PSNR 包含位姿插值误差。性能评价口径保持一致。

## IPC2 环境

使用 IPC2 现有的算法环境。显式设置以下变量可切换到其它安装位置。对于存在的 IPC2、车载环境路径，工作台会自动识别；有独立 `.deps` 安装时亦可使用。

| 环境变量 | 配置目标 |
|---|---|
| WORKBENCH_VGGT_PYTHON、WORKBENCH_VGGT_REPO、WORKBENCH_VGGT_WEIGHTS | VGGT 独立环境、代码及模型 |
| WORKBENCH_COLMAP_PYTHON | 含 pycolmap 和 SciPy 的 Python，默认沿用 VGGT 环境 |
| WORKBENCH_FASTGS_PYTHON、WORKBENCH_FASTGS_REPO | FastGS 环境及源码 |
| WORKBENCH_THREEDGS_PYTHON、WORKBENCH_THREEDGS_REPO | 3DGS 环境及源码 |
| WORKBENCH_SDS_PYTHON、WORKBENCH_SDS_REPO | FastGS + SDS-GS 环境及其 FastGS 目录 |
| WORKBENCH_SDS_MAP、WORKBENCH_SDS_WEIGHTS | MambaVision 原始 map.py 及模型权重 |
| WORKBENCH_DIFIX_PYTHON、WORKBENCH_DIFIX_REPO、WORKBENCH_DIFIX_RUNTIME、WORKBENCH_DIFIX_WEIGHTS | Difix 独立环境及模型 |

在 IPC2 从仓库根目录启动测试版：

```bash
python3 reconstruction_ui/serve.py --port 8771
```

选择算法后由服务自动派发工作任务。不同工作台实例应使用不同的任务目录，GPU 计算任务应按实际可用资源安排。

旧命令行也支持选择算法：

```bash
dash reconstruct_fastgs.sh --images /path/to/images --timestamps /path/to/timestamps.csv \
  --output /path/to/new-run --preprocessing colmap --colmap-matching auto \
  --reconstruction 3dgs --iterations 3000 --long-edge 518 --live-preview
```

修复可以直接在网页选择，也可在出结果后手动运行。V1.0 默认 VGGT + FastGS 的历史数据和 CLI 参数仍受支持。

## 开发验收（IPC2）

2026-12-22 使用既有 30 帧越野场景，25 帧训练、5 帧留出，518 长边，每种重建仅运行 10 步用于接线验收。验证包括：

- VGGT + FastGS：生成相机、PLY、中间进度、训练渲染和留出渲染。
- COLMAP + 3DGS + Difix3D：25 帧成功注册，训练后采用 2 个伪视角和 3 步模型优化，输出优化模型与评价报告。
- VGGT + FastGS + SDS-GS + Difix 选区：25 张训练热力图通过校验，生成 PLY、训练/留出渲染与修复报告。
- 页面算法列表接口、三阶段选择、动态 COLMAP/Difix3D 参数及无效算法拒绝已验证。

以上短步数运行用于功能验证，不能作为算法间准确率与速度的正式比较。正式实验应固定输入、评价视角、迭代次数或资源预算与收敛策略。
