# Instinct Onboard

> 📄 中文版本：[README_ZH.md](README_ZH.md)

This is the onboard code for Project Instinct. Dsgiend for supporting the inference of the network on different robot manufacturing platforms.

***NOTE*** Current projects are only tested on Ubuntu 22.04 and ROS2 Humble with Unitree G1's Jetson Orin NX, 29Dof version.

## Prerequisites
- Ubuntu
- ROS2
- Python

### Installation (Unitree G1 Jetson Orin NX)

- JetPack
    ```bash
    sudo apt-get update
    sudo apt install nvidia-jetpack
    ```

- Install crc module

    Follow the instruction of [crc_module](https://github.com/ZiwenZhuang/g1_crc) and copy the product (`crc_module.so`) to where you launch the python script.

- Install `unitree_hg` and `unitree_go` message definitions


### Installation (Common)

- Make sure mcap storage for ros2 installed
    ```bash
    sudo apt install ros-{ROS_VERSION}-rosbag2-storage-mcap
    ```

- python virtual environment
    ```bash
    sudo apt-get install python3-venv
    python3 -m venv instinct_venv
    source instinct_venv/bin/activate
    ```

- Install onboard python packages with automatic GPU detection (But with no OpenCV libraries)
    ```bash
    pip install -e .
    ```
    This will automatically detect if GPU/CUDA is available and install the appropriate ONNX Runtime version.

    - Installation options:
        ```bash
        # Default installation (includes all dependencies including OpenCV libraries)
        pip install -e .[all]

        # No OpenCV dependencies installation
        pip install -e .[noopencv]
        ```

- Make sure `cv2` is accessible in the python environment. You can test it by running `import cv2` in the python shell.

    - `pip install opencv-python` or follow the instruction on [Geek for Geeks](https://www.geeksforgeeks.org/python/getting-started-with-opencv-cuda-module/) to build your own OpenCV with CUDA support.

- Notes:
    - ONNX Runtime version is auto-detected (GPU if available, CPU otherwise)
    - Use environment variables to override detection: `FORCE_CPU=1 pip install -e .` or `FORCE_GPU=1 pip install -e .`
    - If you want to build your GPU version OpenCV from source, you can install `instinct_onboard` with `[noopencv]` option.


## Code Structure Introduction

### ROS nodes

- In `instinct_onboard/ros_nodes/`, you can find the ROS nodes that are used to communicate with the robot.

- To avoid diamond inheritance, each function-specific ROS node should be implemented in a dedicated file with Mixin class.

- Please inherit everything you need in the script as well as the state machine logic in your main-entry script. (in `scripts/`)

### Agents

- In `instinct_onboard/agents/`, you can find the agents that are used to run the network (as well as collect the observations).

- Do NOT scale the action of the network output. The action scaling happens in the ros node side.

## Navigation deployment variants

Navigation bundles contain separate depth encoder and actor ONNX models.
The two earlier variants also use saved observation normalization in `policy_normalizer.npz`.

| Variant | Default launcher | Raw input / actor input |
| --- | --- | --- |
| Original single command frame, `model_29000.pt` | `bash scripts/run_g1_navigation_mj.sh` | 5541 / 965 |
| Eight command frames, `model_30000.pt` | `bash scripts/run_g1_navigation_cmdhist8_mj.sh` | 5562 / 986 |
| SuperMimic term-wise eight-frame history, `2026-12-02/model_40000.pt` | `bash scripts/run_g1_navigation_supermimic_mj.sh` | 5376 / 896 |

All launchers default to dry-run; real motor commands require `--nodryrun`.
The launchers retain their model directories. The eight-frame bundle is stored separately
in `models/g1_navigation_cmdhist8_2026-11-27_10-41-09_30000`. Keep each bundle's
configuration, metadata, normalizer, ONNX models and `actor.onnx.data` together.
The new SuperMimic bundle is `models/g1_navigation_supermimic_2026-12-02_40000`:
it stacks each observation term separately, scales angular velocity by 0.25 and
joint velocity by 0.05, and uses 128 depth features without empirical normalization.

R1 selects zero-command mode; L1 enables joystick navigation. Zero-command mode
uses the same policy and preserves history: the eight-frame variant takes eight
zero-command samples to replace the previous commands. **L2 or R2 stops motors
and exits; L1+R1 is not an emergency stop in this entry point.** All variants have
been checked offline, but have not been validated on a physical robot. See
[Navigation deployment instructions](DEPLOY_NAVIGATION.md) for download, transfer,
operation and export commands.
