"""Package split Navigation exports with onboard configuration and checkpoint verification."""

import argparse
import copy
import hashlib
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml
from instinct_rl.modules import EmpiricalNormalization, EncoderActorCritic

from instinct_onboard.navigation_observations import supermimic_observation_format
from instinct_onboard.normalizer import Normalizer
from instinct_onboard.robot_cfgs import G1_29Dof_TorsoBase_MJ


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class NavigationPolicy(torch.nn.Module):
    """Apply the saved normalizer only when the training policy used one."""

    def __init__(self, policy, normalizer):
        super().__init__()
        self.policy = policy
        self.normalizer = normalizer

    def forward(self, observation):
        if self.normalizer is not None:
            observation = self.normalizer(observation)
        return self.policy.act_inference(observation)


def load_policy(checkpoint):
    run = checkpoint.parent
    env = yaml.safe_load((run / "params/env.yaml").read_text())
    agent = yaml.safe_load((run / "params/agent.yaml").read_text())
    terms = env["observations"]["policy"]["terms"]
    policy_cfg = copy.deepcopy(agent["policy"])
    policy_class = policy_cfg.pop("class_name")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if policy_class == "EncoderMoEActorCritic":
        from instinct_rl.modules import EncoderMoEActorCritic

        if agent["normalizers"]:
            raise ValueError("Navigation SuperMimic expects fixed scales without normalizers.")
        formats = {
            "policy": supermimic_observation_format(terms),
            "critic": {"base_lin_vel": (24,), **supermimic_observation_format(terms)},
        }
        if list(env["observations"]["critic"]["terms"]) != list(formats["critic"]):
            raise ValueError("Unexpected Navigation SuperMimic critic observation order.")
        policy = EncoderMoEActorCritic(formats, 29, **policy_cfg)
        policy.load_state_dict(state["model_state_dict"], strict=True)
        return NavigationPolicy(policy, None).eval(), env, agent, state["iter"]
    if list(terms) != ["velocity_commands", "depth_image", "proprio"]:
        raise ValueError("Expected Navigation observation order: command, depth, proprio.")
    command_frames = terms["velocity_commands"]["history_length"] or 1
    if command_frames not in (1, 8) or terms["proprio"]["history_length"] != 10:
        raise ValueError("Expected one or eight command frames and ten complete proprioceptive frames.")
    if terms["proprio"]["func"] != "instinct_mj.tasks.navigation.mdp:proprio":
        raise ValueError("Expected Navigation proprioception.")
    if any(terms[name]["scale"] is not None or terms[name]["clip"] is not None for name in terms):
        raise ValueError("Unexpected observation scaling/clipping; verify the deployment contract first.")
    if policy_class != "EncoderActorCritic":
        raise ValueError("Expected Navigation EncoderActorCritic.")
    formats = {
        "policy": {"velocity_commands": (3 * command_frames,), "depth_image": (8, 18, 32), "proprio": (930,)},
        "critic": {"proprio": (93,)},
    }
    policy = EncoderActorCritic(formats, 29, **policy_cfg)
    policy.load_state_dict(state["model_state_dict"], strict=True)
    norm_cfg = copy.deepcopy(agent["normalizers"]["policy"])
    if norm_cfg.pop("class_name") != "EmpiricalNormalization":
        raise ValueError("Expected saved empirical observation normalization.")
    normalizer = EmpiricalNormalization(3 * command_frames + 4608 + 930, **norm_cfg)
    normalizer.load_state_dict(state["policy_normalizer_state_dict"], strict=True)
    return NavigationPolicy(policy, normalizer).eval(), env, agent, state["iter"]


def build_configuration(env, robot_mjcf):
    """Translate saved robot/camera fields into the existing onboard configuration format."""
    joints = [j.attrib["name"] for j in ET.parse(robot_mjcf).findall(".//worldbody//joint") if j.get("type") != "free"]
    if joints != G1_29Dof_TorsoBase_MJ.sim_joint_names:
        raise ValueError("Training MJCF order does not match G1_29Dof_TorsoBase_MJ.")
    robot = env["scene"]["entities"]["robot"]
    if robot["sort_actuators"]:
        raise ValueError("Expected native MJCF actuator order.")
    actions = copy.deepcopy(env["actions"])
    if list(actions) != ["joint_pos"] or actions["joint_pos"]["actuator_names"] != [".*"]:
        raise ValueError("Expected a full-joint position policy.")
    action = actions["joint_pos"]
    action.update(class_type="JointPositionAction", asset_name=action.pop("entity_name"))
    action["joint_names"] = action.pop("actuator_names")
    actuators, effort = {}, np.zeros(29)
    for index, source in enumerate(robot["articulation"]["actuators"]):
        actuators[f"pd_{index}"] = {
            "class_type": "BuiltinPdActuator",
            "joint_names_expr": source["target_names_expr"],
            "stiffness": source["stiffness"],
            "damping": source["damping"],
            "effort_limit": source["effort_limit"],
        }
        for i, name in enumerate(joints):
            if any(re.fullmatch(pattern, name) for pattern in source["target_names_expr"]):
                if effort[i] != 0:
                    raise ValueError(f"Multiple actuators configured for {name}.")
                effort[i] = source["effort_limit"]
    if np.any(effort <= 0):
        raise ValueError("Incomplete actuator limits.")
    dt = float(env["sim"]["mujoco"]["timestep"]) * env["decimation"]
    if not np.isclose(dt, 0.02):
        raise ValueError("Expected the Navigation 20 ms policy period.")
    camera = copy.deepcopy(next(s for s in env["scene"]["sensors"] if s["name"] == "camera"))
    camera["pattern_cfg"] = camera.pop("pattern")
    camera["update_period"] = camera["update_period"] or dt
    noise = camera["noise_pipeline"]
    if (camera["pattern_cfg"]["height"], camera["pattern_cfg"]["width"]) != (36, 64):
        raise ValueError("Expected a 64x36 training camera.")
    if (
        noise["crop_and_resize"]["crop_region"] != [18, 0, 16, 16]
        or noise["crop_and_resize"]["resize_shape"] is not None
    ):
        raise ValueError("Expected Navigation crop to 32x18.")
    # Deployment uses measured camera data, without adding training-only corruption or latency.
    noise.pop("depth_randomization", None)
    terms = copy.deepcopy(env["observations"]["policy"]["terms"])
    depth = terms["depth_image"]["params"]
    if depth["num_output_frames"] != 8 or depth["history_skip_frames"] != 5:
        raise ValueError("Expected eight depth frames sampled every five policy ticks.")
    terms["velocity_commands"]["func"] = "base_velocity_cmd"
    terms["depth_image"]["func"] = "delayed_visualizable_image"
    depth["delayed_frame_ranges"] = [0, 0]
    for term in terms.values():
        term["noise"] = None
    deployment = {
        "source": "InstinctMJ",
        "task": "navigation",
        "robot_class_name": "G1_29Dof_TorsoBase_MJ",
        "control_dt": dt,
        "effort_limits": effort.tolist(),
    }
    return {
        "deployment": deployment,
        "scene": {"robot": {"init_state": robot["init_state"], "actuators": actuators}, "camera": camera},
        "observations": {"policy": terms},
        "actions": actions,
    }, joints


def verify_export(model, exported, encoder_filename):
    """Compare split ONNX against checkpoint inference with the saved observation preprocessing."""
    for filename in (encoder_filename, "actor.onnx"):
        onnx.checker.check_model(str(exported / filename))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    encoder = ort.InferenceSession(
        str(exported / encoder_filename), sess_options=options, providers=["CPUExecutionProvider"]
    )
    actor = ort.InferenceSession(str(exported / "actor.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
    normalizer = Normalizer(load_path=str(exported / "policy_normalizer.npz")) if model.normalizer is not None else None
    rng = np.random.default_rng(29000)
    slices, observation_dim = {}, 0
    for name, shape in model.policy.obs_segments.items():
        size = int(np.prod(shape))
        slices[name] = slice(observation_dim, observation_dim + size)
        observation_dim += size
    depth = slices["depth_image"]
    commands = slices["velocity_commands"]
    command_frames = (commands.stop - commands.start) // 3
    observations, actions, max_error = [], [], 0.0
    with torch.inference_mode():
        for i in range(64):
            observation = rng.normal(0, 0.3, (1, observation_dim)).astype(np.float32)
            observation[:, commands] = rng.uniform([-0.5, -0.25, -1], [1, 0.25, 1], (command_frames, 3)).reshape(1, -1)
            observation[:, depth] = rng.uniform(0, 1, (1, 4608))
            if "proprio" in slices:
                observation[:, slices["proprio"]].reshape(1, 10, 93)[:, :, :3] = [0, 0, -1]
            else:
                observation[:, slices["projected_gravity"]].reshape(1, 8, 3)[:] = [0, 0, -1]
            if i < 2:
                observation[:, depth] = i
            expected = model(torch.from_numpy(observation)).numpy()
            normalized = normalizer.normalize(observation) if normalizer is not None else observation
            latent = encoder.run(None, {encoder.get_inputs()[0].name: normalized[:, depth].reshape(1, 8, 18, 32)})[0]
            actor_input = np.concatenate((normalized[:, : depth.start], normalized[:, depth.stop :], latent), axis=1)
            actual = actor.run(None, {actor.get_inputs()[0].name: actor_input})[0]
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
            max_error = max(max_error, float(np.max(np.abs(actual - expected))))
            observations.append(observation[0])
            actions.append(expected[0])
    np.savez_compressed(exported / "verification_inputs.npz", observations=observations, actions=actions)
    return {"samples": 64, "max_action_abs_error": max_error, "atol": 1e-4, "rtol": 1e-4}


def export(checkpoint, output_dir, robot_mjcf, split_export_dir=None):
    checkpoint, output_dir = checkpoint.resolve(), output_dir.resolve()
    if output_dir == checkpoint.parent or output_dir in checkpoint.parents or checkpoint.parent in output_dir.parents:
        raise ValueError("The output directory must be separate from the training run.")
    split_export_dir = (split_export_dir or checkpoint.parent / "exported").resolve()
    source_metadata = json.loads((split_export_dir / "metadata.json").read_text())
    if "checkpoint_sha256" in source_metadata and source_metadata["checkpoint_sha256"] != sha256(checkpoint):
        raise ValueError("Split ONNX exports and checkpoint differ.")
    model, env, agent, iteration = load_policy(checkpoint)
    supermimic = model.normalizer is None
    formats = {name: list(shape) for name, shape in model.policy.obs_segments.items()}
    if "obs_format" in source_metadata and list(source_metadata["obs_format"]["policy"].items()) != list(
        formats.items()
    ):
        raise ValueError("Split ONNX observation layout differs from the checkpoint configuration.")
    command_frames = env["observations"]["policy"]["terms"]["velocity_commands"]["history_length"] or 1
    observation_dim = sum(int(np.prod(shape)) for shape in formats.values())
    config, joints = build_configuration(env, robot_mjcf)
    exported = output_dir / "exported"
    exported.mkdir(parents=True, exist_ok=True)
    encoder_filename = "0-depth_encoder.onnx" if supermimic else "0-depth_image.onnx"
    filenames = [encoder_filename, "actor.onnx", "verification.json"]
    if not supermimic:
        filenames.append("policy_normalizer.npz")
    for filename in (encoder_filename + ".data", "actor.onnx.data"):
        if (split_export_dir / filename).exists():
            filenames.append(filename)
    for filename in filenames:
        shutil.copy2(split_export_dir / filename, exported / filename)
    verification = verify_export(model, exported, encoder_filename)
    actor_input_dim = observation_dim - 4608 + (128 if supermimic else 32)
    metadata = {
        **source_metadata,
        "format": "instinct_mj_navigation_v3" if supermimic else "instinct_mj_navigation_v2",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_iteration": int(iteration),
        "training_env_sha256": sha256(checkpoint.parent / "params/env.yaml"),
        "training_agent_sha256": sha256(checkpoint.parent / "params/agent.yaml"),
        "robot_mjcf_sha256": sha256(robot_mjcf),
        "joint_names": joints,
        "raw_observation_dim": observation_dim,
        "actor_input_dim": actor_input_dim,
        "command_frames": command_frames,
        "proprio_frames": 8 if supermimic else 10,
        "depth_shape": [8, 18, 32],
        "depth_frame_offsets": [35, 30, 25, 20, 15, 10, 5, 0],
        "verification": verification,
    }
    if supermimic:
        metadata.update(normalization=None, observation_layout="term_major", depth_latent_dim=128)
        metadata["obs_format"] = {
            "policy": formats,
            "critic": {name: list(shape) for name, shape in model.policy.critic_obs_segments.items()},
        }
    else:
        metadata["normalization_eps"] = model.normalizer.eps
        metadata["proprio_frame_order"] = [
            "projected_gravity",
            "base_ang_vel",
            "joint_pos_rel",
            "joint_vel",
            "last_action",
        ]
    (exported / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (exported / "policy.onnx").unlink(missing_ok=True)
    (output_dir / "params").mkdir(exist_ok=True)
    (output_dir / "params/env.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (output_dir / "params/agent.yaml").write_text(yaml.safe_dump(agent, sort_keys=False))
    source = output_dir / "source"
    source.mkdir(exist_ok=True)
    for name in ("env.yaml", "agent.yaml"):
        shutil.copy2(checkpoint.parent / "params" / name, source / name)
    shutil.copy2(robot_mjcf, source / robot_mjcf.name)
    print(json.dumps({"output_dir": str(output_dir), "verification": verification}, indent=2))
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--robot-mjcf", type=Path, required=True)
    parser.add_argument("--split-export-dir", type=Path, help="Defaults to the checkpoint run's exported directory")
    args = parser.parse_args()
    export(args.checkpoint, args.output_dir, args.robot_mjcf, args.split_export_dir)
