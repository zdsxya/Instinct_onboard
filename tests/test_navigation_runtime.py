"""Navigation ONNX, observation history and entry-state tests without robot transport."""

import argparse
import ast
import contextlib
import io
import re
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2  # Keep native modules loaded outside the temporary ROS module registry.
import numpy as np
import onnxruntime
import yaml
from test_parkour_runtime import RecordingSession, _ros_stubs

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "models/g1_navigation_2026-11-26_13-38-30_29000"


class TestNavigationRuntime(unittest.TestCase):
    bundle = BUNDLE
    command_frames = 1

    @classmethod
    def setUpClass(cls):
        if not (cls.bundle / "exported/actor.onnx").exists():
            raise unittest.SkipTest("Export the Navigation bundle first.")
        cls.stack = contextlib.ExitStack()
        cls.addClassCleanup(cls.stack.close)
        cls.stack.enter_context(patch.dict(sys.modules, _ros_stubs()))
        cls.stack.enter_context(patch.object(sys, "path", [str(ROOT), *sys.path]))
        from instinct_onboard.agents.navigation_agent import NavigationAgent
        from instinct_onboard.ros_nodes.base import RealNode

        class Measurements(RealNode):
            def __init__(self):
                super().__init__("offline", robot_class_name="G1_29Dof_TorsoBase_MJ", dryrun=True)
                self.depth_resolution = (64, 36)
                self.depth_fps = 60
                self.base_velocity_cmd = np.zeros(3, dtype=np.float32)
                self.gravity = np.array([0, 0, -1], dtype=np.float32)
                self.gyro = np.zeros(3, dtype=np.float32)
                self.depth = np.ones((36, 64), dtype=np.float32)

            def _get_projected_gravity_obs(self):
                return self.gravity

            def _get_base_ang_vel_obs(self):
                return self.gyro

            def refresh_camera_data(self):
                return True

            def get_depth_image(self):
                return self.depth

            def send_joint_command(self, *args, **kwargs):
                raise AssertionError("No hardware commands in offline tests.")

        cls.node = Measurements()
        with contextlib.redirect_stdout(io.StringIO()):
            cls.agent = NavigationAgent(str(cls.bundle), cls.node)
        cls.session = RecordingSession(cls.agent.ort_sessions["actor"])
        cls.encoder = RecordingSession(cls.agent.ort_sessions["depth_encoder"])
        cls.agent.ort_sessions["actor"] = cls.session
        cls.agent.ort_sessions["depth_encoder"] = cls.encoder

    def setUp(self):
        self.agent.reset()
        self.node.base_velocity_cmd[:] = 0
        self.node.joint_pos_[:] = self.agent.default_joint_pos
        self.node.joint_vel_[:] = 0
        self.node.gravity[:] = [0, 0, -1]
        self.node.gyro[:] = 0
        self.node.depth[:] = 1.25
        get_observation = self.agent._get_observation

        def record_observation():
            self.raw_observation = get_observation()
            return self.raw_observation

        observer = patch.object(self.agent, "_get_observation", side_effect=record_observation)
        observer.start()
        self.addCleanup(observer.stop)

    def test_complete_frames_command_history_and_depth_stride(self):
        frames, depths, commands = [], [], []
        command_dim = 3 * self.command_frames
        depth_end = command_dim + 4608
        for tick in range(45):
            self.node.base_velocity_cmd[:] = [tick / 100, -0.1, 0.3]
            self.node.gyro[:] = [tick / 10, -0.3, 0.1]
            self.node.joint_pos_[:] = self.agent.default_joint_pos + tick / 1000
            self.node.joint_vel_[:] = tick / 10
            self.node.depth[:] = tick / 20
            frame = np.concatenate(
                (
                    self.node.gravity,
                    self.node.gyro,
                    self.node.joint_pos_ - self.agent.default_joint_pos,
                    self.node.joint_vel_,
                    self.agent.last_policy_action.copy(),
                )
            )
            frames.append(frame)
            depths.append(tick / 50)
            commands.append(self.node.base_velocity_cmd.copy())
            target, _ = self.agent.step()
            raw = self.raw_observation
            self.assertEqual(raw.shape, (depth_end + 930,))
            expected_commands = np.stack(
                [commands[max(0, tick - age)] for age in range(self.command_frames - 1, -1, -1)]
            )
            np.testing.assert_array_equal(raw[:command_dim].reshape(self.command_frames, 3), expected_commands)
            expected_frames = np.stack([frames[max(0, tick - age)] for age in range(9, -1, -1)])
            np.testing.assert_allclose(raw[depth_end:].reshape(10, 93), expected_frames, atol=1e-7)
            selected = np.array([depths[max(0, tick - age)] for age in range(35, -1, -5)])
            np.testing.assert_allclose(
                raw[command_dim:depth_end].reshape(8, 18, 32),
                np.broadcast_to(selected[:, None, None], (8, 18, 32)),
                atol=1e-6,
            )
            term = self.agent.action_terms[0]
            np.testing.assert_allclose(
                target.position, self.agent.default_joint_pos + self.session.outputs[0][0] * term.scale, atol=1e-6
            )
            np.testing.assert_array_equal(target.kp, self.agent.p_gains)
            np.testing.assert_array_equal(target.kd, self.agent.d_gains)

    def test_reset_backfills_complete_frame_and_clears_action(self):
        self.agent.step()
        self.agent.reset()
        self.node.gyro[:] = [1, 2, 3]
        self.node.depth[:] = 2
        self.node.base_velocity_cmd[:] = [0.2, -0.1, 0.3]
        self.agent.step()
        raw = self.raw_observation
        command_dim = 3 * self.command_frames
        depth_end = command_dim + 4608
        np.testing.assert_array_equal(
            raw[:command_dim].reshape(self.command_frames, 3),
            np.broadcast_to(self.node.base_velocity_cmd, (self.command_frames, 3)),
        )
        history = raw[depth_end:].reshape(10, 93)
        np.testing.assert_array_equal(history, np.broadcast_to(history[-1], history.shape))
        np.testing.assert_array_equal(history[:, -29:], 0)
        np.testing.assert_array_equal(history[-1, 3:6], [1, 2, 3])
        np.testing.assert_allclose(raw[command_dim:depth_end], 0.8, atol=1e-6)

    def test_zero_command_replaces_history_one_tick_at_a_time(self):
        self.node.base_velocity_cmd[:] = [0.5, 0, 0]
        self.agent.step()
        self.node.base_velocity_cmd.fill(0)
        for zero_frames in range(1, self.command_frames + 1):
            self.agent.step()
            commands = self.raw_observation[: 3 * self.command_frames].reshape(-1, 3)
            np.testing.assert_array_equal(commands[-zero_frames:], 0)
            np.testing.assert_array_equal(commands[: self.command_frames - zero_frames, 0], 0.5)

    def test_mixed_command_history_configuration_is_rejected(self):
        term = self.agent.cfg["observations"]["policy"]["velocity_commands"]
        with patch.dict(term, history_length=1 if self.command_frames == 8 else 8):
            with self.assertRaisesRegex(ValueError, "command history must match"):
                self.agent._load_models()
        self.agent.command_frames = self.command_frames

    def test_mixed_onnx_shape_is_rejected(self):
        for name, shape in (
            ("depth_encoder", [1, 8, 18, 31]),
            ("actor", [1, 965 if self.command_frames == 8 else 986]),
        ):
            with self.subTest(model=name), patch.dict(self.agent.ort_sessions):
                wrong = Mock()
                wrong.get_inputs.return_value = [types.SimpleNamespace(shape=shape)]
                sessions = [wrong, self.session] if name == "depth_encoder" else [self.encoder, wrong]
                with patch.object(onnxruntime, "InferenceSession", side_effect=sessions):
                    with self.assertRaisesRegex(ValueError, "Expected Navigation ONNX shapes"):
                        self.agent._load_models()

    def test_exported_actions_match_original_checkpoint_fixtures(self):
        with np.load(self.bundle / "exported/verification_inputs.npz") as fixtures:
            for observation, expected in zip(fixtures["observations"], fixtures["actions"]):
                with patch.object(self.agent, "_get_observation", return_value=observation):
                    self.agent.step()
                np.testing.assert_allclose(self.agent.last_policy_action, expected, atol=1e-4, rtol=1e-4)

    def test_encoder_preprocessing_and_actor_uses_latent_last(self):
        self.agent.step()
        with np.load(self.bundle / "exported/policy_normalizer.npz") as data:
            normalized = (self.raw_observation[None] - data["mean"]) / (data["std"] + float(data["eps"]))
        command_dim = 3 * self.command_frames
        depth_end = command_dim + 4608
        encoder_input = self.encoder.inputs[self.encoder.get_inputs()[0].name]
        actor_input = self.session.inputs[self.session.get_inputs()[0].name]
        self.assertEqual(encoder_input.dtype, np.float32)
        self.assertEqual(actor_input.dtype, np.float32)
        np.testing.assert_array_equal(encoder_input, normalized[:, command_dim:depth_end].reshape(1, 8, 18, 32))
        np.testing.assert_array_equal(actor_input[:, :command_dim], normalized[:, :command_dim])
        np.testing.assert_array_equal(actor_input[:, command_dim:-32], normalized[:, depth_end:])
        np.testing.assert_array_equal(actor_input[:, -32:], self.encoder.outputs[0])

    def test_nonfinite_sensor_and_action_are_rejected(self):
        self.node.gyro[0] = np.nan
        with self.assertRaisesRegex(RuntimeError, "sensor data"):
            self.agent.step()
        self.node.gyro[:] = 0
        self.agent.reset()
        with patch.object(self.session, "run", return_value=[np.full((1, 29), np.nan)]):
            with self.assertRaisesRegex(RuntimeError, "non-finite action"):
                self.agent.step()

    def test_joint_defaults_scaling_and_gains_match_saved_training_config(self):
        source = yaml.safe_load((self.bundle / "source/env.yaml").read_text())
        robot = source["scene"]["entities"]["robot"]
        joint_names = self.node.sim_joint_names
        defaults = robot["init_state"]["joint_pos"]
        scales = source["actions"]["joint_pos"]["scale"]
        for i, name in enumerate(joint_names):
            default = next((value for pattern, value in defaults.items() if re.fullmatch(pattern, name)), 0)
            scale = next(value for pattern, value in scales.items() if re.fullmatch(pattern, name))
            actuator = next(
                a
                for a in robot["articulation"]["actuators"]
                if any(re.fullmatch(pattern, name) for pattern in a["target_names_expr"])
            )
            self.assertAlmostEqual(self.agent.default_joint_pos[i], default, places=6)
            self.assertAlmostEqual(self.agent.action_terms[0].scale[i], scale, places=6)
            np.testing.assert_allclose(self.agent.p_gains[i], actuator["stiffness"], rtol=1e-6)
            np.testing.assert_allclose(self.agent.d_gains[i], actuator["damping"], rtol=1e-6)


class TestNavigationCommandHistory8Runtime(TestNavigationRuntime):
    bundle = ROOT / "models/g1_navigation_cmdhist8_2026-11-27_10-41-09_30000"
    command_frames = 8


class TestNavigationSuperMimicRuntime(TestNavigationRuntime):
    bundle = ROOT / "models/g1_navigation_supermimic_2026-12-02_40000"
    command_frames = 8

    def test_complete_frames_command_history_and_depth_stride(self):
        frames, depths = [], []
        joint_ids = np.arange(29, dtype=np.float32)
        for tick in range(45):
            self.node.base_velocity_cmd[:] = [tick / 100, -0.1, 0.3]
            self.node.gravity[:] = [tick / 1000, -tick / 2000, -1]
            self.node.gyro[:] = [tick / 10, -0.3, 0.1]
            self.node.joint_pos_[:] = self.agent.default_joint_pos + joint_ids / 100 + tick / 1000
            self.node.joint_vel_[:] = joint_ids / 10 + tick / 10
            self.node.depth[:] = tick / 20
            frames.append(
                (
                    self.node.gyro.copy() * 0.25,
                    self.node.gravity.copy(),
                    self.node.base_velocity_cmd.copy(),
                    self.node.joint_pos_ - self.agent.default_joint_pos,
                    (self.node.joint_vel_ - self.agent.default_joint_vel) * 0.05,
                    self.agent.last_policy_action.copy(),
                )
            )
            depths.append(tick / 50)
            target, _ = self.agent.step()
            self.assertEqual(self.raw_observation.shape, (5376,))
            expected_terms = [
                np.stack([frames[max(0, tick - age)][term] for age in range(7, -1, -1)]).flatten() for term in range(6)
            ]
            np.testing.assert_allclose(self.raw_observation[:768], np.concatenate(expected_terms), atol=1e-7)
            selected = np.array([depths[max(0, tick - age)] for age in range(35, -1, -5)])
            np.testing.assert_allclose(
                self.raw_observation[768:].reshape(8, 18, 32),
                np.broadcast_to(selected[:, None, None], (8, 18, 32)),
                atol=1e-6,
            )
            np.testing.assert_allclose(
                target.position,
                self.agent.default_joint_pos + self.session.outputs[0][0] * self.agent.action_terms[0].scale,
                atol=1e-6,
            )

    def test_reset_backfills_complete_frame_and_clears_action(self):
        self.agent.step()
        self.agent.reset()
        self.node.gyro[:] = [1, 2, 3]
        self.node.depth[:] = 2
        self.node.base_velocity_cmd[:] = [0.2, -0.1, 0.3]
        self.agent.step()
        raw = self.raw_observation
        for start, stop, width in ((0, 24, 3), (24, 48, 3), (48, 72, 3), (72, 304, 29), (304, 536, 29), (536, 768, 29)):
            history = raw[start:stop].reshape(8, width)
            np.testing.assert_array_equal(history, np.broadcast_to(history[-1], history.shape))
        np.testing.assert_array_equal(raw[:24].reshape(8, 3)[-1], [0.25, 0.5, 0.75])
        np.testing.assert_array_equal(raw[48:72].reshape(8, 3)[-1], self.node.base_velocity_cmd)
        np.testing.assert_array_equal(raw[536:768], 0)
        np.testing.assert_allclose(raw[768:], 0.8, atol=1e-6)

    def test_zero_command_replaces_history_one_tick_at_a_time(self):
        self.node.base_velocity_cmd[:] = [0.5, 0, 0]
        self.agent.step()
        self.node.base_velocity_cmd.fill(0)
        for zero_frames in range(1, 9):
            self.agent.step()
            commands = self.raw_observation[48:72].reshape(8, 3)
            np.testing.assert_array_equal(commands[-zero_frames:], 0)
            np.testing.assert_array_equal(commands[: 8 - zero_frames, 0], 0.5)

    def test_encoder_preprocessing_and_actor_uses_latent_last(self):
        self.agent.step()
        self.assertIsNone(self.agent.normalizer)
        encoder_input = self.encoder.inputs[self.encoder.get_inputs()[0].name]
        actor_input = self.session.inputs[self.session.get_inputs()[0].name]
        self.assertEqual(actor_input.shape, (1, 896))
        self.assertEqual(encoder_input.dtype, np.float32)
        self.assertEqual(actor_input.dtype, np.float32)
        np.testing.assert_array_equal(encoder_input, self.raw_observation[768:].reshape(1, 8, 18, 32))
        np.testing.assert_array_equal(actor_input[:, :768], self.raw_observation[None, :768])
        np.testing.assert_array_equal(actor_input[:, 768:], self.encoder.outputs[0])

    def test_changed_scale_history_and_term_order_are_rejected(self):
        terms = self.agent.cfg["observations"]["policy"]
        for name, update in (
            ("base_ang_vel", {"scale": 1.0}),
            ("joint_vel", {"scale": None}),
            ("joint_pos", {"history_length": 10}),
            ("actions", {"func": "joint_pos_rel"}),
        ):
            with self.subTest(term=name), patch.dict(terms[name], update):
                with self.assertRaisesRegex(ValueError, "observation configuration"):
                    self.agent._load_models()
        reordered = {"projected_gravity": terms["projected_gravity"], **terms}
        with patch.dict(self.agent.cfg["observations"], policy=reordered):
            with self.assertRaisesRegex(ValueError, "term order"):
                self.agent._load_models()

    def test_previous_action_is_raw_and_joint_velocity_is_relative(self):
        raw_action = np.linspace(-3, 3, 29, dtype=np.float32)
        with patch.object(self.session, "run", return_value=[raw_action[None]]):
            self.agent.step()
        with patch.object(self.agent, "default_joint_vel", np.ones(29, dtype=np.float32)):
            self.node.joint_vel_[:] = 3
            self.agent.step()
        np.testing.assert_array_equal(self.raw_observation[536:768].reshape(8, 29)[-1], raw_action)
        np.testing.assert_allclose(self.raw_observation[304:536].reshape(8, 29)[-1], 0.1, atol=1e-7)


class TestNavigationEntry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = ROOT / "scripts/g1_navigation.py"
        tree = ast.parse(script.read_text())
        definitions = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
        cls.namespace = {
            "RealsenseMPCamera": type("Camera", (), {}),
            "UnitreeNode": type("Transport", (), {}),
            "AgentStatus": types.SimpleNamespace(Working=0, Reached=1),
            "np": np,
            "argparse": argparse,
            "Path": Path,
        }
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(script), "exec"), cls.namespace)

    def setUp(self):
        self.node = self.namespace["G1NavigationNode"].__new__(self.namespace["G1NavigationNode"])
        self.node.mode = "cold_start"
        self.node.deadband = 0.1
        self.node.base_velocity_cmd = np.zeros(3, dtype=np.float32)
        self.joy = types.SimpleNamespace(R1=False, L1=False, ly=1.0, lx=-1.0, rx=1.0)
        self.node._joystick = types.SimpleNamespace(data=self.joy)
        self.node.policy = Mock()
        self.node.policy.step.return_value = (object(), 0)
        self.node.cold_start = Mock()
        self.node.cold_start.step.return_value = (object(), 0)
        self.node.send_target_joint_state = Mock(return_value=True)
        self.node.get_logger = Mock(return_value=Mock())

    def test_cold_start_and_mode_gating_preserve_policy_history(self):
        self.joy.R1 = True
        self.node.main_loop_callback()
        self.assertEqual(self.node.mode, "cold_start")
        self.node.cold_start.step.return_value = (object(), 1)
        self.node.main_loop_callback()
        self.assertEqual(self.node.mode, "stand")
        self.node.policy.reset.assert_called_once()
        self.joy.R1, self.joy.L1 = False, True
        self.node.main_loop_callback()
        np.testing.assert_array_equal(self.node.base_velocity_cmd, [1, 0.25, -1])
        self.joy.R1 = True
        self.node.main_loop_callback()
        np.testing.assert_array_equal(self.node.base_velocity_cmd, 0)
        self.assertEqual(self.node.mode, "stand")
        self.node.policy.reset.assert_called_once()

    def test_reverse_lateral_yaw_and_deadband(self):
        self.joy.ly, self.joy.lx, self.joy.rx = -1, 1, -1
        np.testing.assert_array_equal(self.node._compute_velocity_from_joystick(), [-0.5, -0.25, 1])
        self.joy.ly, self.joy.lx, self.joy.rx = 0.05, -0.05, 0
        np.testing.assert_array_equal(self.node._compute_velocity_from_joystick(), 0)

    def test_default_dryrun_and_failed_send(self):
        parse = self.namespace["parse_args"]
        self.assertFalse(parse(["--logdir", str(BUNDLE)]).nodryrun)
        self.assertTrue(parse(["--logdir", str(BUNDLE), "--nodryrun"]).nodryrun)
        self.node.mode = "stand"
        self.node.send_target_joint_state.return_value = False
        with self.assertRaisesRegex(RuntimeError, "Failed to send"):
            self.node.main_loop_callback()

    def test_l2_r2_use_existing_immediate_motor_shutdown(self):
        stub = types.ModuleType("unitree_go.msg")
        stub.WirelessController = type("WirelessController", (), {})
        with patch.dict(sys.modules, {"unitree_go": types.ModuleType("unitree_go"), "unitree_go.msg": stub}):
            from instinct_onboard.joystick import UnitreeJoyStick
            from instinct_onboard.robot_cfgs import UnitreeWirelessButtons

            for button in (UnitreeWirelessButtons.L2, UnitreeWirelessButtons.R2):
                transport = Mock()
                joystick = UnitreeJoyStick(transport)
                with self.assertRaises(SystemExit):
                    joystick._joy_stick_callback(types.SimpleNamespace(keys=button, lx=0, ly=0, rx=0, ry=0))
                transport._turn_off_motors.assert_called_once()

    def test_exception_and_keyboard_interrupt_stop_motors_and_close_node(self):
        if not (BUNDLE / "params/env.yaml").exists():
            self.skipTest("Export the Navigation bundle first.")
        args = self.namespace["parse_args"](["--logdir", str(BUNDLE)])
        for error in (RuntimeError("policy failed"), KeyboardInterrupt()):
            node, ros = Mock(), Mock()
            ros.spin.side_effect = error
            replacements = {
                "yaml": yaml,
                "rclpy": ros,
                "G1NavigationNode": Mock(return_value=node),
                "NavigationAgent": Mock(),
                "ColdStartAgent": Mock(),
            }
            with patch.dict(self.namespace, replacements):
                if isinstance(error, RuntimeError):
                    with self.assertRaisesRegex(RuntimeError, "policy failed"):
                        self.namespace["main"](args)
                else:
                    self.namespace["main"](args)
            node._turn_off_motors.assert_called_once()
            node.destroy_node.assert_called_once()
            ros.shutdown.assert_called_once()


if __name__ == "__main__":
    unittest.main()
