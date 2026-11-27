```bash
# 训练电脑：替换 USER 和 G1_IP，将适配代码和已导出的 model_50000 部署包传到 G1。
rsync -az --exclude='.git' --exclude='.venv' --exclude='__pycache__' \
  /home/aaa/instinct_onboard/ USER@G1_IP:~/instinct_onboard/
```

```bash
# G1：使用已配置 ROS2 Humble、Unitree 消息、ros2_numpy、crc_module、
# RealSense 和 ONNX Runtime 的部署环境；下面两个“实际路径”替换成机上路径。
source /opt/ros/humble/setup.bash
source /实际路径/unitree_ros2_ws/install/setup.bash
source /实际路径/instinct_venv/bin/activate
cd ~/instinct_onboard
python -m pip install --no-deps -e .

# 若 crc_module.so 尚未加入 Python 搜索路径，放到 ~/instinct_onboard/ 下。
# 正式启动，向机器人发送控制命令。
bash scripts/run_g1_parkour_mj.sh --nodryrun

# R1：初始姿态就绪后进入零速模式；跑酷中按 R1 返回零速模式。
# L1：启用跑酷；左摇杆前推控制前进，右摇杆左右控制转向。
# L2 或 R2：急停并退出。Ctrl+C：停止程序并关闭电机。
# 不发送电机控制时，启动命令去掉 --nodryrun。
```
