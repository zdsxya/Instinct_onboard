"""Offline Parkour regression tests; ROS transport is replaced, policy code is real.

Run with the InstinctMJ Python environment after exporting the deployment bundle:
    ../InstinctMJ/.venv/bin/python -m unittest discover -s tests -p test_parkour_runtime.py
"""

import ast
import contextlib
import importlib
import io
import json
import sys
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torchvision.transforms.functional import gaussian_blur

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE = REPO_ROOT / "models" / "g1_parkour_2026-09-09_10-30-48_50000"


def _ros_stubs():
    """Only replace unavailable ROS transport/message imports, never the agent."""
    modules = {}

    def module(name, **attributes):
        value = types.ModuleType(name)
        value.__dict__.update(attributes)
        modules[name] = value
        return value

    class Node:
        def __init__(self, *args, **kwargs):
            self._logger = types.SimpleNamespace(info=lambda *args, **kwargs: None)

        def get_logger(self):
            return self._logger

    module("rclpy")
    module("rclpy.node", Node=Node)
    for package, names in {
        "builtin_interfaces": ["Time"],
        "geometry_msgs": ["TransformStamped"],
        "sensor_msgs": ["CameraInfo", "Image", "PointCloud2", "PointField"],
        "std_msgs": ["String"],
    }.items():
        parent = module(package)
        parent.msg = module(f"{package}.msg", **{name: type(name, (), {}) for name in names})
    module("tf2_ros", StaticTransformBroadcaster=type("StaticTransformBroadcaster", (), {}))
    module("ros2_numpy")
    return modules


class RecordingSession:
    """Capture real ONNX inputs and outputs without replacing inference."""

    def __init__(self, session):
        self.session = session
        self.inputs = None
        self.outputs = None

    def __getattr__(self, name):
        return getattr(self.session, name)

    def run(self, output_names, inputs):
        self.inputs = {name: value.copy() for name, value in inputs.items()}
        self.outputs = self.session.run(output_names, inputs)
        return self.outputs


class TestParkourRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (BUNDLE / "exported" / "actor.onnx").is_file():
            raise unittest.SkipTest(f"Export the deployment bundle first: {BUNDLE}")
        cls._stack = contextlib.ExitStack()
        cls.addClassCleanup(cls._stack.close)
        cls._stack.enter_context(patch.dict(sys.modules, _ros_stubs()))
        cls._stack.enter_context(patch.object(sys, "path", [str(REPO_ROOT), *sys.path]))
        runtime = importlib.import_module("instinct_onboard.agents.parkour_agent")
        base = importlib.import_module("instinct_onboard.ros_nodes.base")
        cls.cold_start_type = importlib.import_module("instinct_onboard.agents.base").ColdStartAgent
        cls.metadata = json.loads((BUNDLE / "exported" / "metadata.json").read_text())

        class Measurements(base.RealNode):
            def __init__(self):
                super().__init__("offline_test", robot_class_name="G1_29Dof_TorsoBase_MJ", dryrun=True)
                self.depth_resolution = (64, 36)
                self.depth_fps = 60
                self.base_velocity_cmd = np.zeros(3, dtype=np.float32)
                self.angular_velocity = np.zeros(3, dtype=np.float32)
                self.projected_gravity = np.array([0, 0, -1], dtype=np.float32)
                self.depth_image = np.full((36, 64), 1.25, dtype=np.float32)

            def refresh_camera_data(self):
                return True

            def get_depth_image(self):
                return self.depth_image

            def _get_base_ang_vel_obs(self):
                return self.angular_velocity

            def _get_projected_gravity_obs(self):
                return self.projected_gravity

            def send_joint_command(self, *args, **kwargs):
                raise AssertionError("Offline tests must not send robot commands")

        cls.node = Measurements()
        with contextlib.redirect_stdout(io.StringIO()):
            cls.agent = runtime.ParkourAgent(str(BUNDLE), cls.node, depth_vis=False, pointcloud_vis=False)
        cls.actor = RecordingSession(cls.agent.ort_sessions["actor"])
        cls.encoder = RecordingSession(cls.agent.ort_sessions["depth_encoder"])
        cls.agent.ort_sessions["actor"] = cls.actor
        cls.agent.ort_sessions["depth_encoder"] = cls.encoder

    def setUp(self):
        self.node.joint_pos_[:] = self.agent.default_joint_pos
        self.node.joint_vel_[:] = 0
        self.node.angular_velocity[:] = 0
        self.node.projected_gravity[:] = [0, 0, -1]
        self.node.base_velocity_cmd[:] = 0
        self.node.depth_image[:] = 1.25
        self.node.last_sent_target_joint_state = None
        self.agent.reset()

    def test_real_bundle_step_and_joint_targets(self):
        target, status = self.agent.step()
        actor_input = next(iter(self.actor.inputs.values()))
        depth_input = next(iter(self.encoder.inputs.values()))
        self.assertEqual(actor_input.shape, (1, 896))
        self.assertEqual(depth_input.shape, (1, 8, 18, 32))
        self.assertEqual(target.position.shape, (29,))
        self.assertEqual(int(status), 0)
        self.assertTrue(np.isfinite(target.position).all())
        self.assertTrue(target.enable_mask.all())
        np.testing.assert_allclose(depth_input, 0.5, atol=1e-7)
        raw_action = self.actor.outputs[0].reshape(-1)
        expected_target = np.asarray(self.metadata["default_joint_pos"]) + raw_action * np.asarray(
            self.metadata["action_scale"]
        )
        np.testing.assert_allclose(target.position, expected_target, atol=1e-6, rtol=1e-6)

    def test_cold_start_applies_own_gains_without_changing_policy_gains(self):
        policy_kp = self.agent.p_gains.copy()
        policy_kd = self.agent.d_gains.copy()
        cold_start = self.cold_start_type(
            startup_step_size=0.01,
            ros_node=self.node,
            joint_target_pos=self.agent.default_joint_pos,
            action_terms=self.agent.action_terms,
            p_gains=policy_kp * 1.5,
            d_gains=policy_kd * 2.0,
        )
        self.node.joint_pos_[:] = self.agent.default_joint_pos - 0.1
        with contextlib.redirect_stdout(io.StringIO()):
            cold_target, status = cold_start.step()
        self.assertEqual(int(status), 0)
        np.testing.assert_allclose(cold_target.position, self.node.joint_pos_ + 0.01, atol=1e-7)
        np.testing.assert_allclose(cold_target.kp, policy_kp * 1.5)
        np.testing.assert_allclose(cold_target.kd, policy_kd * 2.0)
        np.testing.assert_array_equal(self.agent.p_gains, policy_kp)
        np.testing.assert_array_equal(self.agent.d_gains, policy_kd)
        policy_target, _ = self.agent.step()
        np.testing.assert_array_equal(policy_target.kp, policy_kp)
        np.testing.assert_array_equal(policy_target.kd, policy_kd)

    def test_depth_history_uses_control_ticks_instead_of_camera_fps(self):
        np.testing.assert_array_equal(self.agent.depth_obs_indices, [-36, -31, -26, -21, -16, -11, -6, -1])
        for tick in range(41):
            self.node.depth_image[:] = tick * 0.05
            actual = self.agent._get_depth_image_downsample_obs()
        expected = np.arange(5, 41, 5, dtype=np.float32) * 0.05 / 2.5
        np.testing.assert_allclose(actual[:, 0, 0], expected, atol=1e-7)
        self.assertEqual(actual.shape, (8, 18, 32))

    def test_crop_blur_normalization_matches_training(self):
        # Include valid distances below 0.2 m and values above sensor range.
        rows, columns = np.indices((36, 64), dtype=np.float32)
        raw = (rows * 0.009 + columns * 0.035).astype(np.float32)
        raw[19:23, 17:22] = 0.1
        raw[30:35, 35:43] = 3.0
        self.node.depth_image[:] = raw
        cropped = torch.from_numpy(raw[18:, 16:-16]).unsqueeze(0)
        expected = gaussian_blur(cropped, [3, 3], [1.0, 1.0]).clamp(0, 2.5).numpy()[0] / 2.5
        actual = self.agent._get_depth_image_downsample_obs()
        for frame in actual:
            np.testing.assert_allclose(frame, expected, atol=2e-7, rtol=2e-6)
        np.testing.assert_array_equal(self.node.depth_image, raw)

    def test_proprio_history_is_per_term_and_oldest_first(self):
        values = []
        for tick in range(10):
            self.node.angular_velocity[:] = tick
            self.node.base_velocity_cmd[:] = [tick + 100, tick + 200, tick + 300]
            self.node.joint_vel_[:] = tick + 10
            values = [self.agent._get_single_obs_term(name).reshape(-1) for name in self.agent.proprio_obs_names]
        self.assertEqual(
            self.agent.proprio_obs_names,
            ["base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions"],
        )
        flattened = np.concatenate(values)
        self.assertEqual(flattened.shape, (768,))
        np.testing.assert_array_equal(flattened[:24].reshape(8, 3)[:, 0], np.arange(2, 10) * 0.25)
        np.testing.assert_array_equal(flattened[48:72].reshape(8, 3)[:, 0], np.arange(102, 110))
        np.testing.assert_allclose(flattened[304:536].reshape(8, 29)[:, 0], np.arange(12, 20) * 0.05)

    def test_observation_scaling_does_not_modify_measurements(self):
        self.node.angular_velocity[:] = [1, 2, 3]
        self.node.joint_vel_[:] = np.arange(29, dtype=np.float32) + 1
        original_angular = self.node.angular_velocity.copy()
        original_velocity = self.node.joint_vel_.copy()
        for _ in range(2):
            angular = self.agent._get_single_obs_term("base_ang_vel")
            velocity = self.agent._get_single_obs_term("joint_vel")
            np.testing.assert_allclose(angular[-1], original_angular * 0.25)
            np.testing.assert_allclose(velocity[-1], original_velocity * 0.05)
        np.testing.assert_array_equal(self.node.angular_velocity, original_angular)
        np.testing.assert_array_equal(self.node.joint_vel_, original_velocity)

    def test_last_action_is_previous_raw_policy_output_and_reset_clears_it(self):
        target, _ = self.agent.step()
        previous_action = self.actor.outputs[0].reshape(-1).copy()
        # A different cached actuator target must not redefine the actor's action history.
        target.position[:] = 0
        self.node.last_sent_target_joint_state = target
        self.agent.step()
        actor_input = next(iter(self.actor.inputs.values()))
        action_history = actor_input[0, 536:768].reshape(8, 29)
        np.testing.assert_array_equal(action_history[-1], previous_action)
        np.testing.assert_array_equal(action_history[:-1], np.zeros((7, 29), dtype=np.float32))

        self.node.angular_velocity[:] = [4, 8, 12]
        self.node.depth_image[:] = 2.0
        self.agent.reset()
        self.agent.step()
        actor_input = next(iter(self.actor.inputs.values()))
        depth_input = next(iter(self.encoder.inputs.values()))
        np.testing.assert_array_equal(actor_input[0, 536:768], np.zeros(232, dtype=np.float32))
        np.testing.assert_array_equal(actor_input[0, :24].reshape(8, 3), np.tile([1, 2, 3], (8, 1)))
        np.testing.assert_allclose(depth_input, 0.8, atol=1e-7)


class TestParkourModeTransitions(unittest.TestCase):
    """Execute the entry script's real state machine without constructing ROS."""

    @classmethod
    def setUpClass(cls):
        script = REPO_ROOT / "scripts" / "g1_parkour.py"
        tree = ast.parse(script.read_text())
        definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "G1ParkourNode")
        namespace = {
            "RealsenseMPCamera": type("CameraTransport", (), {}),
            "UnitreeNode": type("RobotTransport", (), {}),
            "AgentStatus": types.SimpleNamespace(Working=0),
            "MAIN_LOOP_FREQUENCY_CHECK_INTERVAL": 0,
            "np": np,
            "time": time,
        }
        exec(compile(ast.Module(body=[definition], type_ignores=[]), str(script), "exec"), namespace)
        cls.node_type = namespace["G1ParkourNode"]
        entry = next(node for node in tree.body if isinstance(node, ast.If) and isinstance(node.test, ast.Compare))
        cls.entry_code = compile(ast.Module(body=[entry], type_ignores=[]), str(script), "exec")

    def setUp(self):
        self.node = self.node_type.__new__(self.node_type)
        self.node.current_agent_name = None
        self.node.base_velocity_cmd = np.zeros(3, dtype=np.float32)
        self.node._joystick = types.SimpleNamespace(
            data=types.SimpleNamespace(R1=False, L1=False, ly=1.0, lx=0.0, rx=0.0)
        )
        self.node._lin_vel_deadband = 0.5
        self.node._ang_vel_deadband = 0.5
        self.node._cmd_px_range = (0.5, 0.5)
        for name in ["_cmd_nx_range", "_cmd_py_range", "_cmd_ny_range", "_cmd_pyaw_range", "_cmd_nyaw_range"]:
            setattr(self.node, name, (0.0, 0.0))
        self.node.get_logger = lambda: types.SimpleNamespace(info=lambda *args, **kwargs: None)
        self.commands = []
        self.node.send_target_joint_state = lambda target: self.commands.append(target) is None
        node = self.node

        class Agent:
            def __init__(self, status):
                self.status = status
                self.resets = 0
                self.velocity_inputs = []

            def reset(self):
                self.resets += 1

            def step(self):
                self.velocity_inputs.append(node.base_velocity_cmd.copy())
                return object(), self.status

        self.cold_start = Agent(status=0)
        self.policy = Agent(status=0)
        self.node.available_agents = {"cold_start": self.cold_start, "stand": self.policy, "parkour": self.policy}

    def test_r1_then_l1_single_model_keeps_history_and_gates_velocity(self):
        self.node.main_loop_callback()
        self.assertEqual(self.node.current_agent_name, "cold_start")
        self.assertEqual(self.cold_start.resets, 1)
        self.assertEqual(len(self.commands), 0)

        self.node._joystick.data.R1 = True
        self.node.main_loop_callback()
        self.assertEqual(self.node.current_agent_name, "cold_start")
        self.cold_start.status = 1
        self.node.main_loop_callback()
        self.assertEqual(self.node.current_agent_name, "stand")
        self.assertEqual(self.policy.resets, 1)

        self.node._joystick.data.R1 = False
        self.node._joystick.data.L1 = True
        self.node.main_loop_callback()
        np.testing.assert_array_equal(self.policy.velocity_inputs[-1], [0, 0, 0])
        self.assertEqual(self.node.current_agent_name, "parkour")
        self.assertEqual(self.policy.resets, 1)

        self.node._joystick.data.L1 = False
        self.node.main_loop_callback()
        np.testing.assert_array_equal(self.policy.velocity_inputs[-1], [0.5, 0, 0])
        self.node._joystick.data.R1 = True
        self.node.main_loop_callback()
        self.assertEqual(self.node.current_agent_name, "stand")
        self.node._joystick.data.R1 = False
        self.node.main_loop_callback()
        np.testing.assert_array_equal(self.policy.velocity_inputs[-1], [0, 0, 0])
        self.assertEqual(self.policy.resets, 1)

    def test_failed_command_does_not_continue_switching_modes(self):
        self.node.current_agent_name = "stand"
        self.node._joystick.data.L1 = True
        self.node.send_target_joint_state = lambda target: False
        with self.assertRaisesRegex(RuntimeError, "Failed to send"):
            self.node.main_loop_callback()
        self.assertEqual(self.node.current_agent_name, "stand")

    def test_cli_defaults_to_dry_run_and_parses_numeric_velocity_ranges(self):
        captured = []
        namespace = {"__name__": "__main__", "main": captured.append, "sys": sys}
        with patch.object(sys, "argv", ["g1_parkour.py", "--logdir", str(BUNDLE)]):
            exec(self.entry_code, namespace)
        self.assertFalse(captured[-1].nodryrun)
        self.assertIsNone(captured[-1].standdir)
        with patch.object(
            sys,
            "argv",
            ["g1_parkour.py", "--logdir", str(BUNDLE), "--lin_vel_range", "0.2", "0.7", "--nodryrun"],
        ):
            exec(self.entry_code, namespace)
        self.assertEqual(captured[-1].lin_vel_range, [0.2, 0.7])
        self.assertTrue(captured[-1].nodryrun)


if __name__ == "__main__":
    unittest.main()
