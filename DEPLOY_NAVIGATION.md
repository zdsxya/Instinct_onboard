# Navigation 部署：单帧与 8 帧指令历史

两个版本使用独立部署包和启动脚本。原单帧模型及默认入口保持不变；新版本对应 `2026-11-27_10-41-09_cmdhist8_proprio10_dr_mirror_amp27_scratch_1024env_30k_save1k/model_30000.pt`。

| 版本 | 单帧（原版） | cmdhist8（新版） |
| --- | --- | --- |
| checkpoint | `model_29000.pt`（2026-11-26） | `model_30000.pt`（2026-11-27） |
| 速度指令 | 当前 `[vx, vy, yaw]`，3 维 | 连续 8 帧，24 维，从旧到新 |
| 本体观测 | 10×93 维 | 10×93 维 |
| 深度历史 | 8×18×32 | 8×18×32 |
| 原始观测 / Actor 输入 | 5541 / 965 维 | 5562 / 986 维 |
| 部署目录（`models/` 下） | `g1_navigation_2026-11-26_13-38-30_29000` | `g1_navigation_cmdhist8_2026-11-27_10-41-09_30000` |
| 启动脚本（`scripts/` 下） | `run_g1_navigation_mj.sh` | `run_g1_navigation_cmdhist8_mj.sh` |

ONNX 包含各自 checkpoint 保存的观测归一化、深度编码器和 Actor。配置、元数据与 ONNX 必须来自同一部署包，不能把新版权重放入旧版目录。启动日志会显示部署目录、command history 帧数和输入维度；新版应为 **8 frames / 5562 values**。

## 在另一台电脑下载

部署包随 Git 保存，下载代码即可获得 ONNX，不需要复制原始 `.pt` 或在机器人端安装 PyTorch。

首次下载：

```bash
git clone https://github.com/zdsxya/Instinct_onboard.git
cd Instinct_onboard
```

已有该个人仓库的克隆时，在其目录执行 `git pull --ff-only`。保留机器人上已有的部署目录和现场修改，建议将本版本传到独立目录，再完成现场环境适配。在下载电脑的仓库根目录执行：

```bash
rsync -az --exclude='.git' --exclude='.venv' --exclude='.cache' --exclude='__pycache__' \
  ./ unitree@192.168.123.164:~/instinct_onboard_cmdhist8/
```

以上 IP 来自已有操作步骤；按现场实际地址调整。本次只做了训练电脑上的离线验证，没有连接机器人。

## G1 环境与 dry-run

可以沿用原部署工作空间已验证的环境加载流程；`setup_env.sh`、`bootstrap_env.sh`、控制权检查脚本属于原工作空间，不由本仓库提供。不要仅凭历史截图认定当前控制权为空。

```bash
ssh unitree@192.168.123.164
cd /home/unitree/Hiking_deploy
source setup_env.sh
export ROS_LOG_DIR="$PWD/.cache/ros_logs"
bash bootstrap_env.sh --check

cd ~/instinct_onboard_cmdhist8
# 新版：默认 dry-run。
bash scripts/run_g1_navigation_cmdhist8_mj.sh
```

若没有该工作空间，按 [README_ZH.md](README_ZH.md) 配置 ROS2、Unitree、RealSense、CRC 和 ONNX Runtime。原项目测试环境为 ROS2 Humble；截图中的 Foxy 环境需要在目标电脑验证，不能据此宣称已兼容。

默认 dry-run 仍读取真实机器人、手柄和相机数据，只向独立测试控制话题发布指令。它不是无硬件仿真。确认日志显示 8 帧、5562 维，传感器和摇杆输入正常后退出。可追加 `--camera-serial 序列号`；`--logdir /实际路径/完整部署包` 会覆盖脚本默认模型路径，请重新核对启动日志。

单帧版仍使用：

```bash
bash scripts/run_g1_navigation_mj.sh
```

## 真实控制的操作步骤

**此处运行 `g1_navigation.py`，不是截图中的 `g1_parkour.py --standdir ...`。Navigation 没有独立 stand 模型，急停为 L2 或 R2；L1+R1 在本入口中不是急停。**

1. 双脚接触平整地面，吊装防倒且允许计划范围内移动，人员避开四肢，线缆留有余量。遥控器开机、摇杆回中。沿用现场已验证的控制权检查流程，确保只运行一个部署实例。
2. 在上述已加载环境的终端、`~/instinct_onboard_cmdhist8` 目录，显式启用新版真实控制：

   ```bash
   bash scripts/run_g1_navigation_cmdhist8_mj.sh --nodryrun
   ```

   模型和输入就绪后会自动执行初始姿态过渡。此常规入口没有定时自动停止；保持终端可见。
3. 初始姿态就绪后单按 R1 再松开，等待 `Zero-command mode; press L1 for Navigation.`。保持摇杆回中，观察姿态。此时仍运行 Navigation 策略。
4. 单按 L1 再松开，启用导航摇杆输入；先保持零速观察，再短距离测试。新版与单帧版均连续映射摇杆速度，不采用截图中 Parkour 的固定 `0.5 m/s` 前进指令。
5. 结束行走时摇杆回中、松开 L1、单按 R1 返回零速度指令模式。8 帧版每 20 ms 更新一次指令历史：归零后第一个推理帧仍可能含 7 帧旧指令，第 8 个零指令采样才全部替换（从首个零样本起约 140 ms）。这不是保证机器人停止的时间，R1 也不是急停。
6. 正常结束时确认吊装可承接整机，再按 Ctrl+C 关闭电机并退出。异常时按 **L2 或 R2** 立即关闭电机并退出；这一路径不等待指令历史清空。确认程序退出、机器人得到支撑后，再按厂家流程安置和关机。

| 操作 | 作用 |
| --- | --- |
| R1 | 初始姿态就绪后进入零速度指令模式；导航中将当前指令归零 |
| L1 | 从零速度指令模式启用导航摇杆控制 |
| 左摇杆上下 | 前后速度，范围 `[-0.5, 1.0] m/s` |
| 左摇杆左右 | 侧移速度，范围 `[-0.25, 0.25] m/s` |
| 右摇杆左右 | 转向速度，范围 `[-1, 1] rad/s` |
| L2 / R2 | 急停，关闭电机并退出 |
| Ctrl+C / 运行异常 | 退出并关闭电机 |

默认初始姿态步长为 `0.05 rad`，手柄死区为 `0.1`。零速/导航模式共用同一策略并保留历史；重置策略时清空旧历史，第一次观测用当前帧补齐。指令历史帧龄为 `[7, 6, 5, 4, 3, 2, 1, 0]`，单帧版为 `[0]`。此入口尚未接入实机定位或全局目标点规划。

## 重新导出（训练电脑，可选）

仅在需要复现导出时执行；下载已包含的部署包无需此步骤。在仓库根目录使用已安装 `instinct_rl`、PyTorch、ONNX 和 ONNX Runtime 的 InstinctMJ Python 环境：

```bash
cd /home/aaa/instinct_onboard
NAV_RUN=/home/aaa/InstinctMJ/logs/instinct_rl/g1_navigation_supermimic/2026-11-27_10-41-09_cmdhist8_proprio10_dr_mirror_amp27_scratch_1024env_30k_save1k
../InstinctMJ/.venv/bin/python -m instinct_onboard.export_navigation \
  --checkpoint "$NAV_RUN/model_30000.pt" \
  --robot-mjcf "$NAV_RUN/source/src/instinct_mj/assets/resources/unitree_g1/xml/g1_29dof_torsobase_popsicle.xml" \
  --output-dir models/g1_navigation_cmdhist8_2026-11-27_10-41-09_30000
```

原单帧版的复现命令：

```bash
../InstinctMJ/.venv/bin/python -m instinct_onboard.export_navigation \
  --checkpoint /home/aaa/InstinctMJ/logs/instinct_rl/g1_navigation_supermimic/2026-11-26_13-38-30_dr_mirror_depth_backward27_scratch_1024env_40k_save1k/model_29000.pt \
  --robot-mjcf models/g1_navigation_2026-11-26_13-38-30_29000/source/g1_29dof_torsobase_popsicle.xml \
  --output-dir .cache/navigation-single-frame
```

导出器从训练 `params/env.yaml` 读取指令帧数，用 `params/agent.yaml` 与 checkpoint 恢复网络和归一化。输出配置、ONNX、元数据、验证输入和训练配置副本；不修改训练目录或原始权重。单帧和 8 帧是目前支持的结构，其他结构会报错。

两版均使用训练关节顺序、默认姿态、PD 增益和力矩限幅。相机缩放至 64×36、裁剪至 32×18、Gaussian blur、0–2.5 m 归一化，每个 20 ms 控制周期记录一帧，按 `[35, 30, 25, 20, 15, 10, 5, 0]` 帧龄取样。部署不注入训练噪声或随机延迟。

## 离线验证

```bash
cd /home/aaa/instinct_onboard
../InstinctMJ/.venv/bin/python -m unittest discover -s tests -p '*runtime.py'
```

导出自动比对 64 组 ONNX/PyTorch 输出，容差为 `atol=rtol=1e-4`。新版最大动作绝对误差约 `1.67e-6`，单帧重新导出约 `2.38e-6`。回归测试分别覆盖两版指令历史顺序与归零过程、完整本体帧、深度取样、上一动作、重置、模型输出，以及配置/ONNX 混用拒绝、手柄范围、模式切换、默认 dry-run、急停和异常清理。

这些检查不发送机器人指令；依赖模型的测试在部署包缺失时会跳过。两版 Navigation 均尚未完成真实机器人验证，上机前仍需核对躯干 IMU、相机安装和目标机环境。

## 排查 R1 接管后手臂快速收拢

R1 从冷启动切到 Navigation 零速度策略，**不会固定手臂，也不加载独立站立模型**。冷启动的 `--startup-step-size` 只约束冷启动阶段；接管后直接使用策略关节目标，没有沿用该限步或做混合过渡。零速度指令只表示期望机体速度为零，不表示关节动作输出为零。

遇到快速夹臂时，先停止实机重复切换。下面的诊断用于定位，不会修改策略输出或增加滤波来掩盖原因。

### 训练电脑：原始 PT 与 ONNX 对照

在本仓库根目录执行，不需要 ROS 或机器人：

```bash
PYTHONPATH="$PWD" OMP_NUM_THREADS=1 ../InstinctMJ/.venv/bin/python scripts/check_navigation_policy.py \
  --logdir models/g1_navigation_cmdhist8_2026-11-27_10-41-09_30000 \
  --output .cache/navigation-cmdhist8-diagnostic.json

PYTHONPATH="$PWD" OMP_NUM_THREADS=1 ../InstinctMJ/.venv/bin/python scripts/check_navigation_policy.py \
  --logdir models/g1_navigation_2026-11-26_13-38-30_29000 \
  --output .cache/navigation-single-diagnostic.json
```

脚本默认从元数据中的路径读取原 `.pt`；移动训练目录后可用 `--checkpoint /实际路径/model_30000.pt` 覆盖。其相邻的 `params/env.yaml`、`params/agent.yaml` 也必须保留。脚本先校验 checkpoint 和训练配置哈希，再比较相同输入下的 PyTorch、ONNX 及按训练配置计算的关节目标。

无 `--snapshot` 时，使用合成的默认关节姿态、竖直重力、零关节速度、零角速度、零指令、零上一动作和四种均匀深度图。**这不是物理仿真，也不是实机事件回放。** 在深度全为 1.25 m 的合成输入下，两版均得到明显不同于默认姿态的首帧目标：

| 关节 | 默认姿态 rad | 单帧 PT 目标 rad | 8 帧 PT 目标 rad |
| --- | --- | --- | --- |
| 左肘 | 0.6000 | 1.1258 | 1.0551 |
| 右肘 | 0.6000 | 0.9840 | 1.0925 |
| 左肩 yaw | 0.0000 | -0.2146 | -0.3121 |
| 右肩 yaw | 0.0000 | 0.2136 | 0.3124 |

对应 ONNX 输出一致，说明这些目标变化在原模型中也存在；不能据此断定现场夹臂一定由模型训练引起。尤其是全零深度输入与 1.25 m 深度输入的手臂目标不同，应检查现场深度有效性。

### G1：只采集当前状态，不执行冷启动或等待 R1

先更新代码并加载机器人环境，在可靠支撑、无其他部署控制进程的条件下运行。诊断不会把机器人摆到默认姿态，不要为了采样再次真实切换 R1。采样时实际姿态会被保存，分析时需考虑它与原事发姿态的差别。

```bash
cd ~/instinct_onboard_cmdhist8
bash scripts/run_g1_navigation_cmdhist8_mj.sh \
  --diagnose-output .cache/navigation-cmdhist8-snapshot.npz

bash scripts/run_g1_navigation_mj.sh \
  --diagnose-output .cache/navigation-single-snapshot.npz
```

程序等待机器人、IMU、手柄与相机数据就绪后，按“首次进入策略”的历史重置方式，使用当前传感器状态推理一次，通过现有动作缩放、力矩限幅和 Unitree 关节映射路径，将消息发布到独立的 **dry-run 测试话题**，保存 NPZ 后自动退出。不会向正常 `/lowcmd` 控制话题发送指令，`--diagnose-output --nodryrun` 会直接报错。输出文件已存在时拒绝覆盖，请换新文件名。

记录包含准确的原始网络输入、原始动作、限幅前目标、测试消息中的电机关节目标/增益、原始关节状态、躯干 IMU、深度图及模型/配置哈希。没有 PyTorch 依赖，不要求机器人上保存 `.pt`。

### 将快照带回训练电脑复算

从能连接 G1 的电脑下载；再把 NPZ 传到有原始 checkpoint 的训练电脑：

```bash
scp unitree@192.168.123.164:~/instinct_onboard_cmdhist8/.cache/navigation-cmdhist8-snapshot.npz ./
```

在训练电脑的仓库根目录执行，替换快照路径：

```bash
PYTHONPATH="$PWD" OMP_NUM_THREADS=1 ../InstinctMJ/.venv/bin/python scripts/check_navigation_policy.py \
  --logdir models/g1_navigation_cmdhist8_2026-11-27_10-41-09_30000 \
  --snapshot /实际路径/navigation-cmdhist8-snapshot.npz \
  --output .cache/navigation-cmdhist8-replay.json
```

单帧快照须配合单帧部署目录。复算检查：模型和配置哈希、PT/ONNX/现场动作一致性、默认关节偏置和缩放、关节状态映射、重力与完整历史、深度预处理、PD 增益，以及最终电机目标映射和力矩限幅。数值不一致会在 JSON 的 `checks` 中标记并以非零退出码结束。

| 结果 | 下一步定位 |
| --- | --- |
| PT 与 ONNX 不一致，或现场动作与本地 ONNX 不一致 | 检查导出、现场模型文件、推理运行库 |
| 动作一致但目标缩放、PD、映射或历史检查失败 | 检查部署配置与对应处理路径 |
| 数值链路全部一致，但输入传感器状态不合理 | 检查 IMU 坐标/安装、深度有效性、状态时间与现场姿态 |
| 输入可信且原 PT 同样产生异常目标 | 再用匹配训练配置的仿真检验策略行为和接管过程 |

`passed=true` 仅表示上述数值检查一致，不表示动作安全或已排除全部部署问题。单次快照不检验传感器时序、物理安装、真实固件执行或闭环反馈，现场夹臂仍需结合这些证据判断。
