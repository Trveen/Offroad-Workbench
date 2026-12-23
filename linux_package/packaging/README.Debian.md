# Offroad-Workbench V1.1 Linux 安装与使用

## 安装

适用于 Ubuntu 22.04 / 24.04 桌面 Linux（车载 GPU 重建还需符合 VGGT 和 FastGS 的 NVIDIA/CUDA 环境）。在安装包所在目录运行：

```bash
sudo apt install ./offroad-workbench_1.1.0-3_all.deb
```

安装依赖来自 Ubuntu 软件仓库。软件会在应用菜单创建 Offroad-Workbench 入口，点击后打开独立窗口。也可以在终端运行：

```bash
offroad-workbench
```

软件在本机回环地址启动 HTTP 服务，并在独立的 GTK/WebKit 窗口展示采集、重建、质量优化及内置 Spark + Three.js 三维查看器。完成任务后可直接查看高斯 PLY 和同步对比 Difix3D 优化模型。窗口中的「在浏览器中打开」可访问相同服务。关闭窗口后后台服务继续运行，以便不中断计算与浏览器访问；在右上角菜单选择「停止后台服务并退出」可结束空闲服务。

## 复用计算环境

安装包包含 Offroad-Workbench 程序和桌面启动入口。VGGT、FastGS、Difix、SIBR、CUDA、ROS 2 和相机驱动仍由独立环境提供。程序可自动检测已经部署的 `~/baha-local-v1` 和 IPC2 `/data/3DGS_Workspace` 环境目录，具体配置以实际文件为准。

运行以下命令检查当前的依赖路径是否存在：

```bash
offroad-workbench --doctor
```

在软件右上角菜单选择「打开环境配置」，或编辑 `~/.config/offroad-workbench/environment.conf`，逐行填写需要覆盖的 `WORKBENCH_...` 变量。显式配置优先于自动检测。修改后需要先停止空闲后台服务，再重新打开软件。新安装机器按照所附工作台安装说明准备模型、算法仓库、Python 环境及 CUDA 等组件：

```bash
less /usr/share/offroad-workbench/app/SETUP.md
```

新机器可将所附源码复制到自己的可写工作目录，再按照 SETUP.md 在该目录安装独立依赖。安装完毕，将 SETUP.md 生成的绝对 `.deps` 路径设为环境配置的 `WORKBENCH_DEPS`。默认依赖根目录为 `~/.local/share/offroad-workbench/deps`。从专用车载工控机访问实际 EBP002 相机时，需具备已部署的 OFFEMMA 驱动和 ROS 2 Humble 环境。可以在网页点击「重新连接车端」，也可以在车端终端运行 `offroad-workbench --camera`。

## 命令行与数据目录

| 命令 | 作用 |
|---|---|
| `offroad-workbench` | 启动独立桌面窗口 |
| `offroad-workbench --browser` | 在默认浏览器打开 |
| `offroad-workbench --start` | 仅启动后台服务，可在 SSH 中运行 |
| `offroad-workbench --start --port 8765` | 空闲时指定本地 HTTP 端口 |
| `offroad-workbench --status` | 显示运行状态和当前本地地址 |
| `offroad-workbench --stop` | 停止空闲的后台服务 |
| `offroad-workbench --doctor` | 检查环境配置和依赖路径 |

默认任务与导入片段目录为 `~/.local/share/offroad-workbench/dashboard-runs`，相机原始录制由采集服务保存在 `~/baha_recordings`。服务日志在 `~/.local/state/offroad-workbench/workbench.log`。新任务目录与既有车端历史项目独立，若需要查看此前的任务，可在环境配置中设置 `WORKBENCH_RUNS_DIR` 指向原任务目录，并先结束使用该目录的其它工作台实例。

软件卸载前如有运行中的后台服务，可以在任务结束后执行 `offroad-workbench --stop`，再执行：

```bash
sudo apt remove offroad-workbench
```

个人数据和模型位于用户目录，可在软件重新安装后继续使用。

## 版本范围

V1.1 支持 VGGT、COLMAP 预处理，FastGS、3DGS、FastGS + SDS-GS 重建，以及 Difix 整帧、选区与 Difix3D 修复。环境检查会显示可以使用的算法。完整说明见 `/usr/share/offroad-workbench/app/MODULAR_PIPELINE.md`。已有 V1.0 安装可使用 APT 升级；升级前结束空闲的软件后台服务，用户的环境配置和任务数据仍在各自的用户目录中。
