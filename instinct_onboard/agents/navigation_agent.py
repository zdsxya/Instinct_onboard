"""Navigation inference with complete proprioceptive frames and saved normalization."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from instinct_onboard.agents.base import AgentStatus
from instinct_onboard.agents.parkour_agent import ParkourAgent
from instinct_onboard.normalizer import Normalizer


class NavigationAgent(ParkourAgent):
    """Reuse Parkour depth acquisition and action packing; preserve Navigation's input order."""

    def __init__(self, logdir, ros_node):
        super().__init__(logdir, ros_node, depth_vis=False, pointcloud_vis=False)

    def _load_models(self):
        exported = Path(self.logdir) / "exported"
        self.metadata = json.loads((exported / "metadata.json").read_text())
        if self.metadata["format"] != "instinct_mj_navigation_v2":
            raise ValueError("Expected a Navigation deployment bundle.")
        if self.metadata["joint_names"] != list(self.ros_node.sim_joint_names):
            raise ValueError("Navigation bundle and robot joint orders differ.")
        self.command_frames = self.cfg["observations"]["policy"]["velocity_commands"]["history_length"] or 1
        if self.command_frames not in (1, 8) or self.metadata["command_frames"] != self.command_frames:
            raise ValueError("Navigation command history must match the bundle metadata (one or eight frames).")
        self.observation_dim = 3 * self.command_frames + 4608 + 930
        if self.metadata["raw_observation_dim"] != self.observation_dim:
            raise ValueError("Navigation observation dimension does not match command history.")
        self.normalizer = Normalizer(load_path=str(exported / "policy_normalizer.npz"))
        if self.normalizer.mean.shape != (self.observation_dim,) or self.normalizer.std.shape != (
            self.observation_dim,
        ):
            raise ValueError("Navigation normalizer dimension does not match command history.")
        for name, filename, input_shape, output_shape in (
            ("depth_encoder", "0-depth_image.onnx", [1, 8, 18, 32], [1, 32]),
            ("actor", "actor.onnx", [1, 3 * self.command_frames + 930 + 32], [1, 29]),
        ):
            session = ort.InferenceSession(str(exported / filename), providers=ort.get_available_providers())
            if session.get_inputs()[0].shape != input_shape or session.get_outputs()[0].shape != output_shape:
                raise ValueError(f"Expected Navigation ONNX shapes {input_shape} -> {output_shape} for {filename}.")
            self.ort_sessions[name] = session

    def _get_proprio_obs(self):
        """One 93-value frame: gravity, torso gyro, relative q, raw qd, previous raw action."""
        return np.concatenate(
            (
                self.ros_node._get_projected_gravity_obs(),
                self.ros_node._get_base_ang_vel_obs(),
                self.ros_node.joint_pos_ - self.default_joint_pos,
                self.ros_node.joint_vel_,
                self.last_policy_action,
            )
        ).astype(np.float32)

    def step(self):
        observation = self._get_observation().reshape(1, -1).astype(np.float32)
        if observation.shape != (1, self.observation_dim) or not np.isfinite(observation).all():
            raise RuntimeError("Invalid Navigation observation shape or non-finite sensor data.")
        normalized = self.normalizer.normalize(observation)
        command_dim = 3 * self.command_frames
        depth_end = command_dim + 4608
        encoder = self.ort_sessions["depth_encoder"]
        depth_latent = encoder.run(
            None, {encoder.get_inputs()[0].name: normalized[:, command_dim:depth_end].reshape(1, 8, 18, 32)}
        )[0]
        actor_input = np.concatenate((normalized[:, :command_dim], normalized[:, depth_end:], depth_latent), axis=1)
        session = self.ort_sessions["actor"]
        action = session.run(None, {session.get_inputs()[0].name: actor_input})[0].reshape(-1)
        if not np.isfinite(action).all():
            raise RuntimeError("Navigation policy returned a non-finite action.")
        target = self.pack_policy_action_to_target_joint_state(action)
        self.last_policy_action[:] = action
        return target, AgentStatus.Working
