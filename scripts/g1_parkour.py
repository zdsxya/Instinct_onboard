import queue
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from sensor_msgs.msg import JointState
from tf2_ros import TransformBroadcaster

import instinct_onboard.robot_cfgs as robot_cfgs
from instinct_onboard.agents.base import AgentStatus, ColdStartAgent
from instinct_onboard.agents.parkour_agent import (
    ParkourAgent,
    ParkourStandAgent,
)
from instinct_onboard.joystick import UnitreeJoyStick
from instinct_onboard.ros_nodes.realsense import RealsenseMPCamera
from instinct_onboard.ros_nodes.unitree import UnitreeNode

MAIN_LOOP_FREQUENCY_CHECK_INTERVAL = 500

"""
G1 Parkour with RealSense depth and a wireless controller.

The model directory contains params/env.yaml and exported ONNX files. InstinctMJ
bundles select their joint order and control period from the deployment config.
Without --standdir, the same depth policy runs with zero velocity commands in
stand mode. R1 enters this mode after cold start and returns to it from parkour;
L1 enables joystick velocity commands. L2 or R2 stops the motors and exits.
Commands are sent to a dry-run topic unless --nodryrun is explicitly supplied.
"""


class G1ParkourNode(RealsenseMPCamera, UnitreeNode):
    def __init__(
        self,
        *args,
        lin_vel_deadband: float = 0.5,
        ang_vel_deadband: float = 0.5,
        cmd_px_range: tuple = (0.5, 0.5),
        cmd_nx_range: tuple = (0.0, 0.0),
        cmd_py_range: tuple = (0.0, 0.0),
        cmd_ny_range: tuple = (0.0, 0.0),
        cmd_pyaw_range: tuple = (0.0, 1.0),
        cmd_nyaw_range: tuple = (0.0, 1.0),
        joystick_topic: str = "/wirelesscontroller",
        control_dt: float = 0.02,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.available_agents = dict()
        self.current_agent_name: str | None = None
        self.control_dt = control_dt

        # Velocity-control parameters — the script writer decides how velocity
        # is computed from joystick input.
        self._lin_vel_deadband = lin_vel_deadband
        self._ang_vel_deadband = ang_vel_deadband
        self._cmd_px_range = cmd_px_range
        self._cmd_nx_range = cmd_nx_range
        self._cmd_py_range = cmd_py_range
        self._cmd_ny_range = cmd_ny_range
        self._cmd_pyaw_range = cmd_pyaw_range
        self._cmd_nyaw_range = cmd_nyaw_range

        # Wire up the wireless controller (joystick).  The default
        # safety-shutdown (turn off motors + SystemExit) is sufficient.
        self._joystick = UnitreeJoyStick(self, joy_stick_topic=joystick_topic)

        # Generic velocity command buffer — populated each main-loop tick
        # from the joystick.  Agents read it via _get_base_velocity_cmd_obs.
        self.base_velocity_cmd = np.zeros(3, dtype=np.float32)

    def register_agent(self, name: str, agent):
        self.available_agents[name] = agent

    def check_buffers_ready(self):
        """Wait for robot state, wireless controller, and the first depth frame."""
        if not super().check_buffers_ready():
            return False
        self.refresh_camera_data()
        return self._joystick.data.ly is not None and self._last_depth_frame_counter > 0

    def start_ros_handlers(self):
        super().start_ros_handlers()
        # build the joint state publisher and base_link tf publisher
        self.joint_state_publisher = self.create_publisher(JointState, "joint_states", 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        # Use the policy's training control period.
        main_loop_duration = self.control_dt
        self.get_logger().info(f"Starting main loop with duration: {main_loop_duration} seconds.")
        self.main_loop_timer = self.create_timer(main_loop_duration, self.main_loop_callback)
        if MAIN_LOOP_FREQUENCY_CHECK_INTERVAL > 1:
            self.main_loop_timer_counter: int = 0  # counter for the main loop timer to assess the actual frequency
            self.main_loop_timer_counter_time = time.time()
            self.main_loop_callback_time_consumptions = queue.Queue(maxsize=MAIN_LOOP_FREQUENCY_CHECK_INTERVAL)

    def main_loop_callback(self):
        main_loop_callback_start_time = time.time()

        # Compute base velocity command from joystick (or any other source the
        # script writer chooses) and write it to the generic ros_node buffer so
        # the agent can read it via _get_base_velocity_cmd_obs.
        self.base_velocity_cmd = (
            self._compute_velocity_from_joystick()
            if self.current_agent_name == "parkour"
            else np.zeros(3, dtype=np.float32)
        )

        if self.current_agent_name is None:
            self.get_logger().info("Starting cold start agent automatically.")
            self.current_agent_name = "cold_start"
            self.available_agents[self.current_agent_name].reset()
            return

        elif self.current_agent_name == "cold_start":
            tjs, status = self.available_agents[self.current_agent_name].step()
            if status != AgentStatus.Working:
                if "stand" in self.available_agents.keys():
                    self.get_logger().info(
                        "ColdStartAgent done, press 'R1' to switch to stand agent.", throttle_duration_sec=10.0
                    )
                else:
                    self.get_logger().info(
                        "ColdStartAgent done, press any direction button to switch to parkour agent.",
                        throttle_duration_sec=10.0,
                    )
            if not self.send_target_joint_state(tjs):
                raise RuntimeError("Failed to send cold-start joint targets.")
            if status != AgentStatus.Working and (self._joystick.data.R1):
                self.get_logger().info("R1 button pressed, switching to stand agent.")
                self.current_agent_name = "stand"
                self.available_agents[self.current_agent_name].reset()

        elif self.current_agent_name == "stand":
            tjs, status = self.available_agents[self.current_agent_name].step()
            if not self.send_target_joint_state(tjs):
                raise RuntimeError("Failed to send zero-command policy targets.")
            if self._joystick.data.L1:
                self.get_logger().info("L1 button pressed, switching to parkour agent.")
                self.current_agent_name = "parkour"
                if self.available_agents["stand"] is not self.available_agents["parkour"]:
                    self.available_agents[self.current_agent_name].reset()

        elif self.current_agent_name == "parkour":
            tjs, status = self.available_agents[self.current_agent_name].step()
            if not self.send_target_joint_state(tjs):
                raise RuntimeError("Failed to send parkour joint targets.")
            if self._joystick.data.R1:
                self.get_logger().info("R1 button pressed, switching to stand agent.")
                self.current_agent_name = "stand"
                if self.available_agents["stand"] is not self.available_agents["parkour"]:
                    self.available_agents[self.current_agent_name].reset()

        # count the main loop timer counter and log the actual frequency every 500 counts
        if MAIN_LOOP_FREQUENCY_CHECK_INTERVAL > 1:
            self.main_loop_callback_time_consumptions.put(time.time() - main_loop_callback_start_time)
            self.main_loop_timer_counter += 1
            if self.main_loop_timer_counter % MAIN_LOOP_FREQUENCY_CHECK_INTERVAL == 0:
                time_consumptions = [
                    self.main_loop_callback_time_consumptions.get() for _ in range(MAIN_LOOP_FREQUENCY_CHECK_INTERVAL)
                ]
                self.get_logger().info(
                    f"Actual main loop frequency: {(MAIN_LOOP_FREQUENCY_CHECK_INTERVAL / (time.time() - self.main_loop_timer_counter_time)):.2f} Hz. Mean time consumption: {np.mean(time_consumptions):.4f} s."
                )
                self.main_loop_timer_counter = 0
                self.main_loop_timer_counter_time = time.time()

    def _compute_velocity_from_joystick(self) -> np.ndarray:
        """Compute [vx, vy, yaw] from the wireless controller axes.

        This is the script writer's decision — other scripts may use a
        different mapping or source entirely.  The result is written to
        ``self.base_velocity_cmd`` so the agent picks it up.
        """
        jy = self._joystick.data
        # left-y for forward/backward
        ly = jy.ly
        if ly > self._lin_vel_deadband:
            vx = (ly - self._lin_vel_deadband) / (1 - self._lin_vel_deadband)
            vx = vx * (self._cmd_px_range[1] - self._cmd_px_range[0]) + self._cmd_px_range[0]
        elif ly < -self._lin_vel_deadband:
            vx = (ly + self._lin_vel_deadband) / (1 - self._lin_vel_deadband)
            vx = vx * (self._cmd_nx_range[1] - self._cmd_nx_range[0]) - self._cmd_nx_range[0]
        else:
            vx = 0.0
        # left-x for side moving left/right
        lx = -jy.lx
        if lx > self._lin_vel_deadband:
            vy = (lx - self._lin_vel_deadband) / (1 - self._lin_vel_deadband)
            vy = vy * (self._cmd_py_range[1] - self._cmd_py_range[0]) + self._cmd_py_range[0]
        elif lx < -self._lin_vel_deadband:
            vy = (lx + self._lin_vel_deadband) / (1 - self._lin_vel_deadband)
            vy = vy * (self._cmd_ny_range[1] - self._cmd_ny_range[0]) - self._cmd_ny_range[0]
        else:
            vy = 0.0
        # right-x for turning left/right
        rx = -jy.rx
        if rx > self._ang_vel_deadband:
            yaw = (rx - self._ang_vel_deadband) / (1 - self._ang_vel_deadband)
            yaw = yaw * (self._cmd_pyaw_range[1] - self._cmd_pyaw_range[0]) + self._cmd_pyaw_range[0]
        elif rx < -self._ang_vel_deadband:
            yaw = (rx + self._ang_vel_deadband) / (1 - self._ang_vel_deadband)
            yaw = yaw * (self._cmd_nyaw_range[1] - self._cmd_nyaw_range[0]) - self._cmd_nyaw_range[0]
        else:
            yaw = 0.0
        return np.array([vx, vy, yaw], dtype=np.float32)


def main(args):
    with open(Path(args.logdir) / "params" / "env.yaml") as stream:
        config = yaml.safe_load(stream)
    deployment = config.get("deployment", {})
    robot_class_name = deployment.get("robot_class_name", "G1_29Dof_TorsoBase")
    control_dt = deployment.get("control_dt", 0.02)
    if args.standdir:
        with open(Path(args.standdir) / "params" / "env.yaml") as stream:
            stand_config = yaml.safe_load(stream)
        stand_robot = stand_config.get("deployment", {}).get("robot_class_name", "G1_29Dof_TorsoBase")
        if stand_robot != robot_class_name:
            raise ValueError("Stand and parkour models must use the same robot joint order.")
    node = None
    rclpy.init()
    try:
        node = G1ParkourNode(
            depth_resolution=(480, 270),
            depth_fps=60,
            camera_serial=args.camera_serial,
            camera_dead_behavior="raise_error",
            joint_pos_protect_ratio=2.0,
            robot_class_name=robot_class_name,
            control_dt=control_dt,
            dryrun=not args.nodryrun,
            lin_vel_deadband=args.lin_vel_deadband,
            ang_vel_deadband=args.ang_vel_deadband,
            cmd_px_range=args.lin_vel_range,
            cmd_pyaw_range=args.ang_vel_range,
            cmd_nyaw_range=args.ang_vel_range,
        )
        parkour_agent = ParkourAgent(
            logdir=args.logdir,
            ros_node=node,
            depth_vis=args.depth_vis,
            pointcloud_vis=args.pointcloud_vis,
        )
        node.register_agent("parkour", parkour_agent)
        if args.standdir:
            stand_agent = ParkourStandAgent(logdir=args.standdir, ros_node=node)
        else:
            stand_agent = parkour_agent
        node.register_agent("stand", stand_agent)

        cold_start_agent = ColdStartAgent(
            startup_step_size=args.startup_step_size,
            ros_node=node,
            joint_target_pos=parkour_agent.default_joint_pos,
            action_terms=parkour_agent.action_terms,
            p_gains=parkour_agent.p_gains * args.kpkd_factor,
            d_gains=parkour_agent.d_gains * args.kpkd_factor,
        )
        node.register_agent("cold_start", cold_start_agent)
        if args.depth_vis or args.pointcloud_vis:
            node.publish_auxiliary_static_transforms("camera_depth_link_transform")
        node.start_ros_handlers()
        node.get_logger().info("Ready: R1 zero-command mode; L1 parkour; L2/R2 emergency stop.")
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("Keyboard interrupt received, shutting down...")
    finally:
        if node is not None:
            try:
                if hasattr(node, "low_cmd_buffer"):
                    node._turn_off_motors()
            finally:
                node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="G1 Parkour Node")
    parser.add_argument(
        "--standdir",
        type=str,
        help="Directory to load the stand agent from",
    )
    parser.add_argument(
        "--logdir",
        type=str,
        required=True,
        help="Directory to load the parkour agent from",
    )
    parser.add_argument(
        "--startup_step_size",
        type=float,
        default=0.2,
        help="Startup step size for the cold start agent (default: 0.2)",
    )
    parser.add_argument(
        "--kpkd_factor",
        type=float,
        default=2.0,
        help="KPKD factor for the cold start agent (default: 2.0)",
    )
    parser.add_argument(
        "--depth_vis",
        action="store_true",
        default=False,
        help="Visualize the depth image (default: False)",
    )
    parser.add_argument(
        "--pointcloud_vis",
        action="store_true",
        default=False,
        help="Visualize the pointcloud (default: False)",
    )
    parser.add_argument(
        "--lin_vel_deadband",
        type=float,
        default=0.5,
        help="Deadband of wireless control for linear velocity (default: 0.5)",
    )
    parser.add_argument(
        "--lin_vel_range",
        type=float,
        nargs=2,
        default=[0.5, 0.5],
        help="Range of linear velocity, only forward (default: [0.5 0.5])",
    )
    parser.add_argument(
        "--ang_vel_deadband",
        type=float,
        default=0.5,
        help="Deadband of wireless control for angular velocity (default: 0.5)",
    )
    parser.add_argument(
        "--ang_vel_range",
        type=float,
        nargs=2,
        default=[0.0, 1.0],
        help="Range of linear velocity, both turn left and turn right (default: [0.0 1.0])",
    )
    parser.add_argument(
        "--nodryrun",
        action="store_true",
        default=False,
        help="Run the node without dry run mode (default: False)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Enable debug mode (default: False)",
    )

    parser.add_argument("--camera-serial", default=None, help="RealSense serial number (default: first device)")
    args = parser.parse_args()
    if args.debug:
        # import typing; typing.TYPE_CHECKING = True
        import debugpy

        ip_address = ("0.0.0.0", 6789)
        print("Process: " + " ".join(sys.argv[:]))
        print("Is waiting for attach at address: %s:%d" % ip_address, flush=True)
        debugpy.listen(ip_address)
        debugpy.wait_for_client()
        debugpy.breakpoint()

    main(args)
