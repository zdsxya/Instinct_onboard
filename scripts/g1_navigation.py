"""G1 Navigation with saved command history; dry-run unless --nodryrun is supplied."""

import argparse
from pathlib import Path

import numpy as np
import rclpy
import yaml

from instinct_onboard.agents.base import AgentStatus, ColdStartAgent
from instinct_onboard.agents.navigation_agent import NavigationAgent
from instinct_onboard.joystick import UnitreeJoyStick
from instinct_onboard.ros_nodes.realsense import RealsenseMPCamera
from instinct_onboard.ros_nodes.unitree import UnitreeNode


class G1NavigationNode(RealsenseMPCamera, UnitreeNode):
    def __init__(self, *, control_dt=0.02, deadband=0.1, **kwargs):
        super().__init__(**kwargs)
        self.control_dt = control_dt
        self.deadband = deadband
        self.base_velocity_cmd = np.zeros(3, dtype=np.float32)
        self.mode = "cold_start"
        # The existing controller callback stops motors and exits on either L2 or R2.
        self._joystick = UnitreeJoyStick(self)

    def check_buffers_ready(self):
        if not super().check_buffers_ready():
            return False
        self.refresh_camera_data()
        joy = self._joystick.data
        return all(value is not None for value in (joy.lx, joy.ly, joy.rx)) and self._last_depth_frame_counter > 0

    def start_ros_handlers(self):
        super().start_ros_handlers()
        self.cold_start.reset()
        self.main_loop_timer = self.create_timer(self.control_dt, self.main_loop_callback)

    def _compute_velocity_from_joystick(self):
        """Body-frame vx, vy and yaw; final training ranges are [-.5, 1], ±.25, ±1."""
        joy = self._joystick.data
        axes = np.clip(np.array([joy.ly, -joy.lx, -joy.rx], dtype=np.float32), -1, 1)
        axes = np.sign(axes) * np.maximum(np.abs(axes) - self.deadband, 0) / (1 - self.deadband)
        return axes * np.array([1.0 if axes[0] >= 0 else 0.5, 0.25, 1.0], dtype=np.float32)

    def main_loop_callback(self):
        joy = self._joystick.data
        if self.mode == "cold_start":
            self.base_velocity_cmd.fill(0)
            target, status = self.cold_start.step()
            if not self.send_target_joint_state(target):
                raise RuntimeError("Failed to send Navigation cold-start targets.")
            if status == AgentStatus.Reached and joy.R1:
                self.policy.reset()
                self.mode = "stand"
                self.get_logger().info("Zero-command mode; press L1 for Navigation.")
            return
        if joy.R1:
            self.mode = "stand"
        elif self.mode == "stand" and joy.L1:
            self.mode = "navigation"
        self.base_velocity_cmd[:] = self._compute_velocity_from_joystick() if self.mode == "navigation" else 0
        target, _ = self.policy.step()
        if not self.send_target_joint_state(target):
            raise RuntimeError("Failed to send Navigation policy targets.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", type=Path, required=True, help="Exported Navigation deployment bundle")
    parser.add_argument("--nodryrun", action="store_true", help="Send commands to the real motor control topic")
    parser.add_argument("--camera-serial", default=None)
    parser.add_argument("--deadband", type=float, default=0.1)
    parser.add_argument("--startup-step-size", type=float, default=0.05)
    args = parser.parse_args(argv)
    if not 0 <= args.deadband < 1 or args.startup_step_size <= 0:
        parser.error("Require 0 <= deadband < 1 and startup-step-size > 0.")
    return args


def main(args):
    with (args.logdir / "params/env.yaml").open() as stream:
        config = yaml.safe_load(stream)
    deployment = config["deployment"]
    if deployment.get("task") != "navigation" or deployment["robot_class_name"] != "G1_29Dof_TorsoBase_MJ":
        raise ValueError("Use a Navigation bundle exported for G1_29Dof_TorsoBase_MJ.")
    node = None
    rclpy.init()
    try:
        node = G1NavigationNode(
            robot_class_name=deployment["robot_class_name"],
            control_dt=deployment["control_dt"],
            deadband=args.deadband,
            dryrun=not args.nodryrun,
            depth_resolution=(480, 270),
            depth_fps=60,
            camera_serial=args.camera_serial,
            camera_dead_behavior="raise_error",
            joint_pos_protect_ratio=2.0,
        )
        node.torque_limits = np.asarray(deployment["effort_limits"], dtype=np.float32)
        node.policy = NavigationAgent(str(args.logdir), node)
        node.get_logger().info(
            f"Navigation bundle: {args.logdir}; command history: {node.policy.command_frames} frames; "
            f"observation: {node.policy.observation_dim} values; actor input: {node.policy.actor_input_dim} values."
        )
        node.cold_start = ColdStartAgent(
            startup_step_size=args.startup_step_size,
            ros_node=node,
            joint_target_pos=node.policy.default_joint_pos,
            action_terms=node.policy.action_terms,
            p_gains=node.policy.p_gains,
            d_gains=node.policy.d_gains,
        )
        node.start_ros_handlers()
        node.get_logger().info("Ready: R1 zero-command mode; L1 Navigation; L2/R2 emergency stop.")
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            try:
                if hasattr(node, "low_cmd_buffer"):
                    node._turn_off_motors()
            finally:
                node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main(parse_args())
