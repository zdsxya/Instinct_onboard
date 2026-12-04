# Instinct Onboard（机器人部署）

> 📄 English version: [README.md](README.md)

本仓库是 Project Instinct 的机器人端部署代码，负责采集机器人观测、运行策略网络，并通过 ROS2 发送关节控制指令。当前部署适配面向 Unitree G1 29 自由度版本，原项目测试环境为 Ubuntu 22.04、ROS2 Humble 和 Jetson Orin NX。

## 任务与运行位置

| 任务 | 当前可用入口 | 运行位置 | 模型格式 |
| --- | --- | --- | --- |
| Parkour 跑酷 | `scripts/run_g1_parkour_mj.sh` → `scripts/g1_parkour.py` | 本仓库，G1 机器人端 | ONNX 部署包及配套配置 |
| Navigation 单帧指令（原版） | `scripts/run_g1_navigation_mj.sh` → `scripts/g1_navigation.py` | 本仓库，G1 机器人端 | 分离 depth/actor ONNX 与归一化参数 |
| Navigation 8 帧指令（cmdhist8） | `scripts/run_g1_navigation_cmdhist8_mj.sh` → `scripts/g1_navigation.py` | 本仓库，G1 机器人端 | 独立 cmdhist8 ONNX 部署包 |
| Navigation SuperMimic（2026-12-02） | `scripts/run_g1_navigation_supermimic_mj.sh` → `scripts/g1_navigation.py` | 本仓库，G1 机器人端 | MoE、8 帧分项观测、固定尺度 |

两种任务均有独立的机器人启动入口。Navigation 适配原单帧 `model_29000.pt`、cmdhist8 `model_30000.pt` 和 2026-12-02 SuperMimic `model_40000.pt`，已完成离线验证，尚未进行真实机器人测试。训练和 MuJoCo 仿真仍在 InstinctMJ 仓库中；克隆本仓库不会同时获得 InstinctMJ。

## 环境准备

### G1 机器人端

准备 ROS2 Humble、Unitree 的 `unitree_hg` / `unitree_go` 消息定义、RealSense SDK 与 Python 绑定，以及可用的 Python 环境。Jetson 上需先配置匹配的 JetPack/CUDA 环境。

- 按照 [g1_crc](https://github.com/ZiwenZhuang/g1_crc) 的说明编译 `crc_module.so`，放入启动目录或 Python 搜索路径。
- 安装或编译 `ros2_numpy`，并确保 Python 能导入 `rclpy`、`cv2` 和 `pyrealsense2`。
- 如需 MCAP 格式的 ROS2 录制支持，安装 `ros-humble-rosbag2-storage-mcap`。

在已经配置好上述依赖的机器人端环境中执行；将示例工作空间和虚拟环境路径替换为实际路径：

```bash
source /opt/ros/humble/setup.bash
source /实际路径/unitree_ros2_ws/install/setup.bash
source /实际路径/instinct_venv/bin/activate
cd ~/instinct_onboard
python -m pip install --no-deps -e .
```

`--no-deps` 适用于依赖已经配好的部署环境。首次安装 Python 依赖时可使用 `python -m pip install -e '.[all]'`；若需保留自己编译的 OpenCV，使用 `python -m pip install -e '.[noopencv]'`。安装脚本会自动选择 ONNX Runtime 的 CPU/GPU 包，也可通过 `FORCE_CPU=1` 或 `FORCE_GPU=1` 覆盖选择；Jetson 上仍需使用与系统匹配的运行库。

### 模型文件

Git 仓库已包含 `models/` 中的 Parkour 和 Navigation 部署包，克隆后即可使用对应的默认启动脚本。默认 Parkour 目录至少需要：

```text
models/g1_parkour_2026-09-09_10-30-48_50000/
├── params/
│   └── env.yaml
└── exported/
    ├── actor.onnx
    └── 0-depth_encoder.onnx
```

配置文件和 ONNX 必须来自同一部署包。Parkour 入口读取 `env.yaml` 中的关节顺序、控制周期和观测配置，不能只替换权重文件。

若需要从 Parkour checkpoint 导出，在已配置好的 **InstinctMJ 仓库**执行：

```bash
cd /home/aaa/InstinctMJ
.venv/bin/python scripts/export_parkour_onboard.py \
  --checkpoint /实际路径/parkour/model_50000.pt \
  --output-dir /home/aaa/instinct_onboard/models/g1_parkour_2026-09-09_10-30-48_50000
```

该导出脚本针对已有的 Parkour 模型结构，不是 Navigation 的通用导出入口。导出后将部署包复制到机器人端相同的相对目录；代码及模型传输示例见 [DEPLOY_PARKOUR.md](DEPLOY_PARKOUR.md)。

## Parkour：机器人端启动

以下命令均在完成环境准备后，从机器人端 `~/instinct_onboard` 目录运行。

### 1. 默认 dry-run

```bash
bash scripts/run_g1_parkour_mj.sh
```

默认模式读取真实机器人状态和相机数据，但将控制指令发布到独立的 dry-run 话题，不向正常电机控制话题发送指令。它仍需要机器人、手柄和相机的数据，不能作为无硬件仿真运行。

可指定其他部署包、RealSense 序列号或开启深度显示：

```bash
bash scripts/run_g1_parkour_mj.sh \
  --logdir /实际路径/parkour部署包 \
  --camera-serial 实际相机序列号 \
  --depth_vis
```

### 2. 实际控制机器人

确认 dry-run 数据与配置正常后，显式加入 `--nodryrun`：

```bash
bash scripts/run_g1_parkour_mj.sh --nodryrun
```

启动脚本默认使用 `--startup_step_size 0.05`、`--kpkd_factor 1.0`，并加载上述 `model_50000` 部署包。程序先执行初始姿态过渡，再由手柄切换控制模式。

| 手柄或键盘操作 | 功能 |
| --- | --- |
| R1 | 初始姿态就绪后进入零速度指令模式；跑酷中返回该模式 |
| L1 | 从零速度指令模式进入跑酷模式，启用摇杆速度指令 |
| 左摇杆前推 | 控制前进速度 |
| 右摇杆左右 | 控制转向 |
| L2 或 R2 | 急停，关闭电机并退出 |
| Ctrl+C | 退出程序并关闭电机 |

默认未提供 `--standdir` 时，零速度指令模式仍由同一个 Parkour 策略运行，不是独立的站立模型。如需使用独立站立模型，可传入 `--standdir /实际路径/站立部署包`；它必须与 Parkour 模型使用相同的关节顺序。

## Navigation：机器人端启动

2026-12-02 的 SuperMimic 模型使用 `bash scripts/run_g1_navigation_supermimic_mj.sh`（默认 dry-run），
对应 `models/g1_navigation_supermimic_2026-12-02_40000/`。原始观测 / Actor 输入为 **5376 / 896** 维，
各项单独堆叠 8 帧，角速度乘 0.25、关节速度乘 0.05，深度编码为 128 维，不使用经验归一化。
完整观测表及重新打包命令见 [Navigation 部署说明](DEPLOY_NAVIGATION.md)。下文继续说明旧版单帧与 cmdhist8 包；
三个入口共用 R1 零指令、L1 导航、L2/R2 急停操作。

Navigation 的单帧版与 8 帧版各有独立部署包，均保留 10 帧完整本体观测和 8 帧深度图。单帧版原始观测为 5541 维、Actor 输入为 965 维；新版为 5562 / 986 维，速度指令按从旧到新堆叠 8 帧。两版均使用分离的 depth/actor ONNX，以及各自 checkpoint 保存的外部观测归一化参数，原单帧默认入口不变。

### 1. 准备部署包

两个部署包均已随 Git 保存，可在另一台电脑下载后传到 G1。完整下载、传输、现场操作及重新导出命令见 [Navigation 部署说明](DEPLOY_NAVIGATION.md)。新版目录为 `models/g1_navigation_cmdhist8_2026-11-27_10-41-09_30000/`，与下列原版具有相同文件结构：

```text
models/g1_navigation_2026-11-26_13-38-30_29000/
├── params/
│   ├── env.yaml
│   └── agent.yaml
└── exported/
    ├── 0-depth_image.onnx
    ├── actor.onnx
    ├── actor.onnx.data
    ├── policy_normalizer.npz
    ├── metadata.json
    ├── verification.json
    └── verification_inputs.npz
```

两版均先使用 `policy_normalizer.npz` 归一化完整观测，再运行深度编码器，最后将指令、本体历史、深度特征依次拼接送入 actor。`actor.onnx.data` 是 actor 的外部权重，下载与传输时必须保留在同一目录。

### 2. 默认 dry-run

在 G1 上完成与 Parkour 相同的环境准备后，从 `~/instinct_onboard` 运行：

```bash
# 新版 8 帧指令历史
bash scripts/run_g1_navigation_cmdhist8_mj.sh

# 原单帧版
bash scripts/run_g1_navigation_mj.sh
```

默认读取真实状态、手柄和相机，将指令发布到独立的 dry-run 话题。可以追加 `--logdir /实际路径/Navigation部署包` 和 `--camera-serial 实际序列号`。

### 3. 实际控制机器人

```bash
# 新版；原单帧版使用 run_g1_navigation_mj.sh。
bash scripts/run_g1_navigation_cmdhist8_mj.sh --nodryrun
```

初始姿态就绪后按 R1 进入零速度指令模式，按 L1 启用导航。左摇杆控制前后和侧移，右摇杆控制转向；R1 将指令归零，L2/R2 急停并退出，Ctrl+C 关闭电机并退出。

**与旧 Parkour 操作截图不同：此入口不使用 `--standdir`，L1+R1 不是急停；急停使用 L2 或 R2。** 8 帧版将当前指令归零后，历史会在 8 个零指令采样后全部替换（从首个零样本起约 140 ms），不保证机器人在该时间内停止。

速度范围为前后 `[-0.5, 1.0] m/s`、侧向 `[-0.25, 0.25] m/s`、转向 `[-1, 1] rad/s`。零速与导航模式共用同一个策略并保留观测历史。此版本由手柄提供速度指令，尚未接入实机定位或目标点规划；上机前需核对相机安装姿态和躯干 IMU。

### 可选：训练电脑上的仿真验证

以下命令在已配置好 Navigation task 的 **InstinctMJ 仓库**运行，不连接机器人。路径对应当前训练电脑，其他电脑需替换：

```bash
cd /home/aaa/InstinctMJ
NAV_CHECKPOINT="$PWD/logs/instinct_rl/g1_navigation_supermimic/2026-11-26_13-38-30_dr_mirror_depth_backward27_scratch_1024env_40k_save1k/model_29000.pt"

# 固定目标点导航，原生窗口显示深度图与轨迹。
.venv/bin/instinct-play Instinct-Navigation-SuperMimic-G1-v0 \
  --checkpoint-file "$NAV_CHECKPOINT" --viewer native

# 手柄速度控制，手柄连接到运行仿真的电脑。
.venv/bin/instinct-teleop navigation_supermimic \
  --checkpoint-file "$NAV_CHECKPOINT" --viewer native
```

仿真使用 `.pt` 模型；机器人入口加载导出的 ONNX 部署包。上述命令对应原单帧 checkpoint。新 checkpoint 需要 InstinctMJ 仿真端也匹配 8 帧 command history；本次修改仅涉及 onboard 部署，不能只替换仿真权重路径而沿用单帧配置。

## 代码结构与离线检查

- `instinct_onboard/ros_nodes/`：机器人通信、状态与相机数据接口。
- `instinct_onboard/agents/`：观测收集、策略推理与动作处理。
- `scripts/`：独立启动入口，负责组合节点、策略和手柄状态机。
- `tests/test_parkour_runtime.py`、`tests/test_navigation_runtime.py`：两种任务的离线回归检查。

已准备两种任务的默认部署包及相邻 InstinctMJ Python 环境时，可从本仓库运行：

```bash
../InstinctMJ/.venv/bin/python -m unittest discover -s tests -p '*runtime.py'
```

离线检查使用替代的 ROS 通信接口，不发送实际机器人控制指令；缺少对应部署包时，依赖该模型的测试会跳过。
