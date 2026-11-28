"""Navigation ONNX, observation history and entry-state tests without robot transport."""

import argparse
import ast
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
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
        if not (cls.bundle / "exported/policy.onnx").exists():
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
        cls.session = RecordingSession(cls.agent.ort_sessions["policy"])
        cls.agent.ort_sessions["policy"] = cls.session

    def setUp(self):
        self.agent.reset()
        self.node.base_velocity_cmd[:] = 0
        self.node.joint_pos_[:] = self.agent.default_joint_pos
        self.node.joint_vel_[:] = 0
        self.node.gravity[:] = [0, 0, -1]
        self.node.gyro[:] = 0
        self.node.depth[:] = 1.25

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
            raw = self.session.inputs["observation"][0]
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
        raw = self.session.inputs["observation"][0]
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
            commands = self.session.inputs["observation"][0, : 3 * self.command_frames].reshape(-1, 3)
            np.testing.assert_array_equal(commands[-zero_frames:], 0)
            np.testing.assert_array_equal(commands[: self.command_frames - zero_frames, 0], 0.5)

    def test_mixed_command_history_configuration_is_rejected(self):
        term = self.agent.cfg["observations"]["policy"]["velocity_commands"]
        with patch.dict(term, history_length=1 if self.command_frames == 8 else 8):
            with self.assertRaisesRegex(ValueError, "command history must match"):
                self.agent._load_models()
        self.agent.command_frames = self.command_frames

    def test_mixed_onnx_shape_is_rejected(self):
        wrong = Mock()
        wrong.get_inputs.return_value = [types.SimpleNamespace(shape=[1, 5541 if self.command_frames == 8 else 5562])]
        with patch.object(onnxruntime, "InferenceSession", return_value=wrong):
            with self.assertRaisesRegex(ValueError, "Expected Navigation ONNX shapes"):
                self.agent._load_models()

    def test_exported_actions_match_original_checkpoint_fixtures(self):
        fixtures = np.load(self.bundle / "exported/verification_inputs.npz")
        for observation, expected in zip(fixtures["observations"], fixtures["actions"]):
            actual = self.session.run(None, {"observation": observation[None]})[0][0]
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)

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

    def test_diagnostic_snapshot_uses_real_dryrun_packing_and_can_be_replayed(self):
        TestNavigationEntry.setUpClass()
        capture = TestNavigationEntry.namespace["capture_navigation_snapshot"]
        transport_stub = types.ModuleType("unitree_hg.msg")
        for name in ("IMUState", "LowCmd", "LowState"):
            setattr(transport_stub, name, type(name, (), {}))
        crc_stub = types.ModuleType("crc_module")
        crc_stub.get_crc = lambda message: 0
        with patch.dict(sys.modules, {"unitree_hg.msg": transport_stub, "crc_module": crc_stub}):
            from instinct_onboard.robot_cfgs import G1_29Dof_TorsoBase_MJ
            from instinct_onboard.ros_nodes.unitree import UnitreeNode

        node = self.node
        node.policy = self.agent
        node.joint_map = G1_29Dof_TorsoBase_MJ.joint_map
        node.low_cmd_topic = "/lowcmd_dryrun_test"
        node.low_cmd_publisher = Mock()
        node.low_cmd_buffer = types.SimpleNamespace(
            motor_cmd=[types.SimpleNamespace(mode=0, q=0, dq=0, tau=0, kp=0, kd=0) for _ in range(29)]
        )
        node._publish_motor_cmd = types.MethodType(UnitreeNode._publish_motor_cmd, node)
        node._get_quat_w_obs = lambda: np.array([1, 0, 0, 0], dtype=np.float32)
        raw_q, raw_qd = np.zeros(29), np.zeros(29)
        raw_q[node.joint_map] = (self.agent.default_joint_pos + np.arange(29) / 10000) * node.joint_signs
        raw_qd[node.joint_map] = np.arange(29) / 1000 * node.joint_signs
        state = types.SimpleNamespace(
            mode_machine=0, motor_state=[types.SimpleNamespace(q=q, dq=dq) for q, dq in zip(raw_q, raw_qd)]
        )
        UnitreeNode._low_state_callback(node, state)
        node.torque_limits = np.array(self.agent.cfg["deployment"]["effort_limits"], dtype=np.float32)
        (ROOT / ".cache").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as directory:
            output = Path(directory) / "snapshot.npz"
            capture(node, output)
            node.low_cmd_publisher.publish.assert_called_once()
            self.assertTrue(all(motor.mode == 0 for motor in node.low_cmd_buffer.motor_cmd))
            with np.load(output, allow_pickle=False) as saved:
                data = {key: saved[key] for key in saved.files}
            np.testing.assert_array_equal(data["observation"], self.session.inputs["observation"])
            np.testing.assert_array_equal(data["action"], self.session.outputs[0])
            self.assertIs(self.agent.ort_sessions["policy"], self.session)
            checkpoint = Path(self.agent.metadata["checkpoint"])
            if checkpoint.is_file():
                command = [
                    sys.executable,
                    str(ROOT / "scripts/check_navigation_policy.py"),
                    "--logdir",
                    str(self.bundle),
                    "--snapshot",
                    str(output),
                    "--output",
                    str(Path(directory) / "report.json"),
                ]
                environment = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1")
                result = subprocess.run(command, env=environment, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                data["motor_q"][16] += 0.5
                np.savez_compressed(output, **data)
                result = subprocess.run(command, env=environment, capture_output=True, text=True)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                report = json.loads((Path(directory) / "report.json").read_text())
                self.assertFalse(report["cases"][0]["checks"]["motor_target_mapping_and_torque_clip"])
            with patch.object(node, "dryrun", False):
                with self.assertRaisesRegex(ValueError, "require dry-run"):
                    capture(node, output)
            node.low_cmd_publisher.publish.assert_called_once()


class TestNavigationCommandHistory8Runtime(TestNavigationRuntime):
    bundle = ROOT / "models/g1_navigation_cmdhist8_2026-11-27_10-41-09_30000"
    command_frames = 8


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
            "json": json,
            "hashlib": hashlib,
        }
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(script), "exec"), cls.namespace)

    def setUp(self):
        self.node = self.namespace["G1NavigationNode"].__new__(self.namespace["G1NavigationNode"])
        self.node.mode = "cold_start"
        self.node.diagnose_output = None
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

    def test_diagnostics_reject_real_control_and_bypass_cold_start(self):
        parse = self.namespace["parse_args"]
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse(["--logdir", str(BUNDLE), "--diagnose-output", "snapshot.npz", "--nodryrun"])
        self.node.diagnose_output = Path("snapshot.npz")
        capture = Mock()
        with patch.dict(self.namespace, capture_navigation_snapshot=capture), self.assertRaises(SystemExit) as error:
            self.node.main_loop_callback()
        self.assertEqual(error.exception.code, 0)
        capture.assert_called_once_with(self.node, self.node.diagnose_output)
        self.node.cold_start.step.assert_not_called()
        self.node.send_target_joint_state.assert_not_called()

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
