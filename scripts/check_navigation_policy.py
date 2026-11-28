"""Compare a Navigation checkpoint, ONNX and optional dry-run snapshot without ROS or motors."""

import argparse
import contextlib
import io
import json
import re
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from instinct_onboard.export_navigation import load_policy, sha256
from instinct_onboard.robot_cfgs import G1_29Dof_TorsoBase_MJ


def joint_values(patterns, names, default=0.0):
    return np.array(
        [
            next((value for pattern, value in patterns.items() if re.fullmatch(pattern, name)), default)
            for name in names
        ],
        dtype=np.float32,
    )


def check_policy(bundle, checkpoint=None, snapshot=None, depths=(0.0, 0.5, 1.25, 2.5)):
    metadata = json.loads((bundle / "exported/metadata.json").read_text())
    checkpoint = checkpoint or Path(metadata["checkpoint"])
    if sha256(checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA-256 does not match this deployment bundle.")
    for name, key in [("env.yaml", "training_env_sha256"), ("agent.yaml", "training_agent_sha256")]:
        if sha256(checkpoint.parent / "params" / name) != metadata[key]:
            raise ValueError(f"Training {name} SHA-256 does not match the export record.")
    with contextlib.redirect_stdout(io.StringIO()):
        model, env, _, _ = load_policy(checkpoint)
    names = metadata["joint_names"]
    if names != G1_29Dof_TorsoBase_MJ.sim_joint_names:
        raise ValueError("Unexpected joint order.")
    defaults = joint_values(env["scene"]["entities"]["robot"]["init_state"]["joint_pos"], names)
    scales = joint_values(env["actions"]["joint_pos"]["scale"], names)
    command_dim = 3 * metadata["command_frames"]
    depth_end = command_dim + 4608
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(bundle / "exported/policy.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
    )
    report = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint), "cases": []}
    saved = None
    if snapshot is not None:
        with np.load(snapshot, allow_pickle=False) as data:
            saved = {key: data[key] for key in data.files}
        for field, path in [("policy_sha256", "exported/policy.onnx"), ("config_sha256", "params/env.yaml")]:
            if saved[field].item() != sha256(bundle / path):
                raise ValueError(f"Snapshot {field} differs from the supplied bundle.")
        if saved["joint_names"].tolist() != names:
            raise ValueError("Snapshot joint order differs from the bundle.")
        observations = [("hardware_snapshot", saved["observation"])]
    else:
        observations = []
        for depth in depths:
            observation = np.zeros((1, metadata["raw_observation_dim"]), dtype=np.float32)
            observation[:, command_dim:depth_end] = np.clip(depth / 2.5, 0, 1)
            observation[:, depth_end:].reshape(10, 93)[:, :3] = [0, 0, -1]
            observations.append((f"synthetic_default_pose_depth_{depth:g}m", observation))
    for label, observation in observations:
        if observation.shape != (1, metadata["raw_observation_dim"]) or not np.isfinite(observation).all():
            raise ValueError("Invalid observation shape or non-finite values.")
        case = {"input": label, "checks": {}, "max_abs_errors": {}}

        def compare(name, actual, expected, atol=1e-5, rtol=1e-5):
            case["checks"][name] = bool(np.allclose(actual, expected, atol=atol, rtol=rtol))
            case["max_abs_errors"][name] = float(np.max(np.abs(actual - expected)))

        with torch.inference_mode():
            pt_action = model(torch.from_numpy(observation)).numpy()
        onnx_action = session.run(None, {session.get_inputs()[0].name: observation})[0]
        compare("pytorch_vs_onnx", onnx_action, pt_action, atol=1e-4, rtol=1e-4)
        pt_target = defaults + pt_action[0] * scales
        onnx_target = defaults + onnx_action[0] * scales
        case["arms"] = [
            {
                "joint": name,
                "default_rad": float(defaults[i]),
                "pytorch_target_rad": float(pt_target[i]),
                "onnx_target_rad": float(onnx_target[i]),
                "delta_from_default_rad": float(pt_target[i] - defaults[i]),
            }
            for i, name in enumerate(names)
            if "shoulder" in name or "elbow" in name
        ]
        if saved is not None:
            compare("recorded_action_vs_onnx", saved["action"], onnx_action, atol=1e-4, rtol=1e-4)
            compare("target_scaling_and_offset", saved["target_position"], onnx_target)
            joint_map = np.array([G1_29Dof_TorsoBase_MJ.real_joint_names.index(name) for name in names])
            signs = G1_29Dof_TorsoBase_MJ.joint_signs
            q = saved["raw_motor_q"][joint_map] * signs
            qd = saved["raw_motor_dq"][joint_map] * signs
            compare("joint_state_mapping", saved["joint_pos"], q)
            compare("joint_velocity_mapping", saved["joint_vel"], qd)
            w, x, y, z = saved["torso_quaternion"]
            compare("imu_quaternion_unit_norm", np.linalg.norm(saved["torso_quaternion"]), 1.0, atol=1e-3)
            gravity = np.array([2 * (w * y - x * z), -2 * (y * z + w * x), 2 * (x * x + y * y) - 1])
            proprio = np.concatenate((gravity, saved["torso_gyro"], q - defaults, qd, np.zeros(29)))
            compare("first_activation_command_history", observation[0, :command_dim], np.zeros(command_dim))
            compare(
                "first_activation_proprio_history",
                observation[0, depth_end:].reshape(10, 93),
                np.tile(proprio, (10, 1)),
            )
            camera = next(sensor for sensor in env["scene"]["sensors"] if sensor["name"] == "camera")
            noise = camera["noise_pipeline"]
            depth = cv2.resize(saved["depth_m"], (64, 36), interpolation=cv2.INTER_NEAREST)
            top, bottom, left, right = noise["crop_and_resize"]["crop_region"]
            depth = depth[top : depth.shape[0] - bottom, left : depth.shape[1] - right]
            blur = noise["gaussian_blur"]
            depth = cv2.GaussianBlur(depth, (blur["kernel_size"], blur["kernel_size"]), blur["sigma"], blur["sigma"])
            depth = np.clip(depth, 0, 2.5) / 2.5
            compare(
                "first_activation_depth_history",
                observation[0, command_dim:depth_end].reshape(8, 18, 32),
                np.tile(depth, (8, 1, 1)),
            )
            kp, kd = saved["motor_kp"][joint_map], saved["motor_kd"][joint_map]
            expected_kp, expected_kd = np.zeros(29), np.zeros(29)
            for actuator in env["scene"]["entities"]["robot"]["articulation"]["actuators"]:
                for i, name in enumerate(names):
                    if any(re.fullmatch(pattern, name) for pattern in actuator["target_names_expr"]):
                        expected_kp[i], expected_kd[i] = actuator["stiffness"], actuator["damping"]
            compare("motor_kp", kp, expected_kp)
            compare("motor_kd", kd, expected_kd)
            clipped = onnx_target.copy()
            if saved["computer_clip_torque"].item():
                clipped = np.clip(
                    clipped, q + (-saved["torque_limits"] + kd * qd) / kp, q + (saved["torque_limits"] + kd * qd) / kp
                )
            compare("motor_target_mapping_and_torque_clip", saved["motor_q"][joint_map], clipped * signs)
            case["sensors"] = {
                "projected_gravity": gravity.tolist(),
                "gyro": saved["torso_gyro"].tolist(),
                "raw_depth_zero_fraction": float(np.mean(saved["depth_m"] == 0)),
                "max_joint_offset_from_default_rad": float(np.max(np.abs(q - defaults))),
            }
        report["cases"].append(case)
    report["passed"] = all(all(case["checks"].values()) for case in report["cases"])
    report["scope"] = (
        "Numerical consistency only; synthetic inputs and a single dry-run snapshot do not validate closed-loop robot behavior."
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Defaults to the checkpoint path in metadata.json")
    parser.add_argument("--snapshot", type=Path, help="NPZ produced by g1_navigation.py --diagnose-output")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = check_policy(args.logdir, args.checkpoint, args.snapshot)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Numerical checks passed: {report['passed']}; report: {args.output}")
    for case in report["cases"]:
        print(case["input"], case["checks"])
        for arm in case["arms"]:
            print(
                f"  {arm['joint']}: default={arm['default_rad']:.4f}, PT target={arm['pytorch_target_rad']:.4f}, "
                f"ONNX target={arm['onnx_target_rad']:.4f} rad"
            )
    raise SystemExit(0 if report["passed"] else 1)
