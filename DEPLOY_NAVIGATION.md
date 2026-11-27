# Navigation 部署

当前版本适配 `model_29000.pt` 的原始训练接口：当前三维速度指令、10 帧完整 93 维本体观测、8×18×32 深度历史。原始观测 5541 维，Actor 输入 965 维；没有扩展指令历史或修改模型权重。

## 导出部署包（训练电脑）

在 `instinct_onboard` 根目录使用已安装 `instinct_rl`、PyTorch、ONNX 和 ONNX Runtime 的 InstinctMJ Python 环境：

```bash
cd /home/aaa/instinct_onboard
../InstinctMJ/.venv/bin/python -m instinct_onboard.export_navigation \
  --checkpoint /home/aaa/InstinctMJ/logs/instinct_rl/g1_navigation_supermimic/2026-11-26_13-38-30_dr_mirror_depth_backward27_scratch_1024env_40k_save1k/model_29000.pt \
  --robot-mjcf /home/aaa/InstinctMJ/src/instinct_mj/assets/resources/unitree_g1/xml/g1_29dof_torsobase_popsicle.xml \
  --output-dir models/g1_navigation_2026-11-26_13-38-30_29000
```

导出器读取训练目录下的 `params/env.yaml`、`params/agent.yaml` 和 checkpoint，在输出目录保存配置、`exported/policy.onnx`、元数据及验证输入。ONNX 已包含原观测归一化、深度编码器和 Actor，不需要在机器人端再运行 PyTorch。导出过程不写入训练目录，并自动比对 64 组 ONNX/PyTorch 推理结果。

该导出器针对当前 Navigation 结构；配置或权重维度不匹配会报错。机器人使用训练时的关节顺序、默认姿态、PD 增益和力矩限幅。相机采用 Parkour 的采集路径，缩放到 64×36、裁剪到 32×18、Gaussian blur、0–2.5 m 归一化，每个 20 ms 控制周期记录一帧，按 `[35, 30, 25, 20, 15, 10, 5, 0]` 的帧龄取样。部署不额外注入训练噪声或随机延迟。

## 传输与启动（G1）

部署包已随代码保存在 `models/` 中，克隆仓库即可获取。也可将本地代码与模型一起传输到 G1；替换 `USER` 和 `G1_IP`：

```bash
rsync -az --exclude='.git' --exclude='.venv' --exclude='__pycache__' \
  /home/aaa/instinct_onboard/ USER@G1_IP:~/instinct_onboard/
```

在 G1 上使用与 Parkour 相同的 ROS2、Unitree、RealSense、CRC 和 ONNX Runtime 环境：

```bash
source /opt/ros/humble/setup.bash
source /实际路径/unitree_ros2_ws/install/setup.bash
source /实际路径/instinct_venv/bin/activate
cd ~/instinct_onboard
python -m pip install --no-deps -e .

# 默认 dry-run：读取硬件数据，发布到独立的测试控制话题。
bash scripts/run_g1_navigation_mj.sh

# 确认配置和传感器正常后，显式启用真实控制。
bash scripts/run_g1_navigation_mj.sh --nodryrun
```

可通过 `--logdir /实际路径/部署包` 指定另一个兼容模型，通过 `--camera-serial 序列号` 选择相机。默认初始姿态步长为 `0.05 rad`，手柄死区为 `0.1`。

| 操作 | 作用 |
| --- | --- |
| R1 | 初始姿态就绪后进入零速度指令模式；导航中立即将指令归零 |
| L1 | 从零速度指令模式启用导航摇杆控制 |
| 左摇杆上下 | 前后速度，范围 `[-0.5, 1.0] m/s` |
| 左摇杆左右 | 侧移速度，范围 `[-0.25, 0.25] m/s` |
| 右摇杆左右 | 转向速度，范围 `[-1, 1] rad/s` |
| L2 / R2 | 急停，关闭电机并退出 |
| Ctrl+C / 运行异常 | 退出并关闭电机 |

零速度指令模式仍运行同一个 Navigation 策略；切换零速/导航模式保留观测历史。此入口由手柄给出机体速度指令，没有接入实机定位与全局目标点规划。

已完成离线推理与状态机验证，尚未进行真实机器人测试。上机时需核对躯干 IMU、相机安装姿态与训练配置，并先运行 dry-run。

## 离线回归

```bash
cd /home/aaa/instinct_onboard
../InstinctMJ/.venv/bin/python -m unittest discover -s tests -p '*runtime.py'
```

测试覆盖完整本体帧顺序、深度取样、上一动作、重置、模型输出、手柄范围、模式切换、默认 dry-run、急停及异常清理，不向机器人发送指令。模型相关测试需要上述部署包。
