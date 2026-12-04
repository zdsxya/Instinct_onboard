"""The term-wise observation contract used by Navigation SuperMimic."""


def supermimic_observation_format(terms):
    """Validate saved term semantics before interpreting the flattened history."""
    expected = {
        "base_ang_vel": (("base_ang_vel",), 3, 0.25),
        "projected_gravity": (("projected_gravity",), 3, None),
        "velocity_commands": (("generated_commands", "base_velocity_cmd"), 3, None),
        "joint_pos": (("joint_pos_rel",), 29, None),
        "joint_vel": (("joint_vel_rel",), 29, 0.05),
        "actions": (("last_action",), 29, None),
        "depth_image": (("IntegerDelayedDepth", "delayed_visualizable_image"), None, None),
    }
    if list(terms) != list(expected):
        raise ValueError("Expected Navigation SuperMimic term order: " + ", ".join(expected))
    formats = {}
    for name, (functions, width, scale) in expected.items():
        term = terms[name]
        frames = 0 if name == "depth_image" else 8
        if (
            term["func"].split(":")[-1] not in functions
            or term["history_length"] != frames
            or not term["flatten_history_dim"]
            or term["scale"] != scale
            or term["clip"] is not None
            or term.get("delay_max_lag", 0) != 0
        ):
            raise ValueError(f"Unexpected Navigation SuperMimic observation configuration for {name}.")
        formats[name] = (8, 18, 32) if width is None else (8 * width,)
    return formats
