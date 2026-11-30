# Navigation 部署：单帧与 8 帧指令历史

两个版本使用独立部署包和启动脚本。两版均已替换为分离的 depth/actor ONNX，checkpoint 和默认入口保持不变；8 帧版本对应 `2026-11-27_10-41-09_cmdhist8_proprio10_dr_mirror_amp27_scratch_1024env_30k_save1k/model_30000.pt`。

| 版本 | 单帧（原版） | cmdhist8（新版） |
| --- | --- | --- |
| checkpoint | `model_29000.pt`（2026-11-26） | `model_30000.pt`（2026-11-27） |
| 速度指令 | 当前 `[vx, vy, yaw]`，3 维 | 连续 8 帧，24 维，从旧到新 |
| 本体观测 | 10×93 维 | 10×93 维 |
| 深度历史 | 8×18×32 | 8×18×32 |
| 原始观测 / Actor 输入 | 5541 / 965 维 | 5562 / 986 维 |
| 部署目录（`models/` 下） | `g1_navigation_2026-11-26_13-38-30_29000` | `g1_navigation_cmdhist8_2026-11-27_10-41-09_30000` |
| 启动脚本（`scripts/` 下） | `run_g1_navigation_mj.sh` | `run_g1_navigation_cmdhist8_mj.sh` |

每个 `exported/` 包含 `0-depth_image.onnx`、`actor.onnx`、`actor.onnx.data`、`policy_normalizer.npz`、`metadata.json` 和验证文件。运行时先按 `(raw_obs - mean) / (std + eps)` 归一化完整观测，将深度部分按 `[1, 8, 18, 32]` 送入编码器，再将归一化后的指令、本体历史、32 维深度特征依次拼接给 Actor。归一化不再内嵌于 ONNX。

配置、元数据、归一化参数与 ONNX 必须来自同一部署包；`actor.onnx.data` 必须与 `actor.onnx` 放在同一目录。部署元数据格式为 `instinct_mj_navigation_v2`，需同时更新代码与模型。启动日志会显示部署目录、command history 帧数和输入维度；新版应为 **8 frames / 5562 values**。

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

## 重新打包分离模型（训练电脑，可选）

仅在更新训练端导出模型时执行；下载已包含的部署包无需此步骤。先在训练端生成上述分离文件及 `metadata.json`、`verification.json`，放在训练 run 的 `exported/` 目录。在仓库根目录使用已安装 `instinct_rl`、PyTorch、ONNX 和 ONNX Runtime 的 InstinctMJ Python 环境：

```bash
cd /home/aaa/instinct_onboard
NAV_RUN=/home/aaa/InstinctMJ/logs/instinct_rl/g1_navigation_supermimic/2026-11-27_10-41-09_cmdhist8_proprio10_dr_mirror_amp27_scratch_1024env_30k_save1k
../InstinctMJ/.venv/bin/python -m instinct_onboard.export_navigation \
  --checkpoint "$NAV_RUN/model_30000.pt" \
  --robot-mjcf "$NAV_RUN/source/src/instinct_mj/assets/resources/unitree_g1/xml/g1_29dof_torsobase_popsicle.xml" \
  --output-dir models/g1_navigation_cmdhist8_2026-11-27_10-41-09_30000
```

原单帧版的打包命令：

```bash
../InstinctMJ/.venv/bin/python -m instinct_onboard.export_navigation \
  --checkpoint /home/aaa/InstinctMJ/logs/instinct_rl/g1_navigation_supermimic/2026-11-26_13-38-30_dr_mirror_depth_backward27_scratch_1024env_40k_save1k/model_29000.pt \
  --robot-mjcf models/g1_navigation_2026-11-26_13-38-30_29000/source/g1_29dof_torsobase_popsicle.xml \
  --output-dir .cache/navigation-single-frame
```

打包器默认读取 checkpoint 同级的 `exported/`，也可用 `--split-export-dir` 指定分离模型目录。它校验导出元数据中的 checkpoint 哈希，从训练 `params/env.yaml` 读取指令帧数，用 `params/agent.yaml` 与 checkpoint 恢复网络和归一化，验证分离 ONNX 的组合输出。输出配置、原样复制的模型及归一化文件、补充部署字段的元数据、验证输入和训练配置副本，并移除旧版 `policy.onnx`；不修改训练目录或原始权重。单帧和 8 帧是目前支持的结构，其他结构会报错。

两版均使用训练关节顺序、默认姿态、PD 增益和力矩限幅。相机缩放至 64×36、裁剪至 32×18、Gaussian blur、0–2.5 m 归一化，每个 20 ms 控制周期记录一帧，按 `[35, 30, 25, 20, 15, 10, 5, 0]` 帧龄取样。部署不注入训练噪声或随机延迟。

## 离线验证

```bash
cd /home/aaa/instinct_onboard
../InstinctMJ/.venv/bin/python -m unittest discover -s tests -p '*runtime.py'
```

打包自动比对 64 组分离 ONNX/PyTorch 输出，容差为 `atol=rtol=1e-4`；误差记录在部署 `metadata.json` 的 `verification` 字段。训练端的原始验证记录单独保存在 `verification.json`。回归测试分别覆盖两版指令历史顺序与归零过程、完整本体帧、深度取样、归一化与 Actor 拼接顺序、上一动作、重置、模型输出，以及配置/ONNX 混用拒绝、手柄范围、模式切换、默认 dry-run、急停和异常清理。

这些检查不发送机器人指令；依赖模型的测试在部署包缺失时会跳过。两版 Navigation 均尚未完成真实机器人验证，上机前仍需核对躯干 IMU、相机安装和目标机环境。
