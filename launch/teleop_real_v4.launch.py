#!/usr/bin/env python3
"""
teleop_real_v4.launch.py — teleop_real.launch.py plus show:=rps. The ego camera sees the operator's two hands; two xArm7 arms follow
the wrists and two Allegro Hand V6 follow the fingers. Arms and hands are each simulated,
rehearsed or real, so the system can be brought up one step at a time
(docs/10_real_teleop_arms_hands.md). Start it with tools/run_teleop_real_v2.sh, which checks the
camera, the arms and the hands first and asks before anything real moves.

Per side, as demo_v2.launch.py:

    demo/demo_tracker_node_v2.py (vision node v5, depth fusion v3)
      /<side>/wrist_pose -> arm/arm_follow_node_v6.py -> /<side>/arm/joint_states -> RViz
                                                       -> arm/xarm_bridge_node_v3.py (arms:=dry|true)
      /<side>/allegro/vision/world_landmarks -> hand/retarget_node_ego.py (the hand repo's retargeting_node_v3.py, guarded) -> hand/hand_bridge_node.py
                                              -> ros2_control: mock hand, or the real hand

Arguments:
  arms:=sim | dry | true     sim: no robot, start from the home pose (config/teleop_real.yaml)
                             dry: bridges read the real arms, send nothing;  true: arms move
  hands:=mock | left | right | both   which hands are the real ones (the others are simulated).
                             A real hand's driver straightens the fingers when it starts.
  source:=realsense | clip:<dir>      camera:=<ego camera YAML> (R_CB; default config/ego_camera.yaml)
  duration:=60 (s; everything stops then)    gpu:=true    rviz:=true
  hand_repo:=~/allegro_vision_teleop
  config:=config/teleop_real.yaml   speeds, radius, scale, joint box (config/teleop_same_15cm.yaml: 1:1)
  arm_speed:=<rad/s>         overrides the config's arm joint speed, follow node and bridge
  sides:=position | tracked  how left and right are told apart (docs/14_left_right.md)
  show:=none | rps           rps: show/rps_node.py sits between the teleop and the bridges and plays
                             rock-paper-scissors (docs/11_ces_show_rps.md);  rps_mode:=fair | reader
"""
import os
import re
import subprocess
from pathlib import Path

import yaml
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node

REPO = Path(__file__).resolve().parents[1]
SIDES = ("left", "right")
REAL_HANDS = {"mock": (), "left": ("left",), "right": ("right",), "both": SIDES}


def _setup(context):
    arg = context.launch_configurations
    if arg["arms"] not in ("sim", "dry", "true") or arg["hands"] not in REAL_HANDS:
        raise RuntimeError("arms must be sim, dry or true; hands must be mock, left, right or both")
    real_arms = arg["arms"] in ("dry", "true")
    real_hands = REAL_HANDS[arg["hands"]]
    hand_repo = Path(os.path.expanduser(arg["hand_repo"]))
    hand_python = str(hand_repo / ".venv" / "bin" / "python")
    retarget_python = os.environ.get("RETARGET_PY", str(hand_repo / ".venv-retarget" / "bin" / "python"))
    arm_python = str(REPO / ".venv-arm" / "bin" / "python")
    vision_python = str(REPO / ".venv-vision" / "bin" / "python")
    layout = yaml.safe_load((REPO / "config" / "arms_sim.yaml").read_text())
    cfg = yaml.safe_load(Path(os.path.expanduser(arg["config"])).read_text())
    if arg["arm_speed"]:
        cfg["follow"]["max_joint_speed"] = cfg["bridge"]["max_joint_speed"] = float(arg["arm_speed"])
    hand_ips = yaml.safe_load((REPO / "config" / "robots.local.yaml").read_text()).get("allegro", {}) if real_hands else {}
    arm_urdf = (REPO / "data" / "models" / "xarm7.urdf").read_text()
    follow = cfg["follow"]
    show = arg["show"] == "rps"
    if arg["show"] not in ("none", "rps"):
        raise RuntimeError("show must be none or rps")
    # With the show, the teleop's outputs go to show/rps_node.py, which passes them on or replaces them.
    arm_out = ["-r", "arm/joint_states:=arm/teleop_joint_states"] if show else []
    hand_out = ["-r", "allegro/target_joints:=allegro/teleop_target_joints"] if show else []

    actions, bridges = [], []
    for side in SIDES:
        base = layout["arms"][side]
        x, y, z = (str(v) for v in base["base_xyz"])
        roll, pitch, yaw = (str(v) for v in base["base_rpy"])
        hand_real = side in real_hands
        follow_cmd = [arm_python, str(REPO / "arm" / ("arm_follow_node_v7.py" if follow.get("position_only", True) else "arm_follow_node_v8.py")),
                      *(["--position-only"] if follow.get("position_only", True) else []),
                      *(["--max-rotation", str(follow["max_rotation_deg"])] if "max_rotation_deg" in follow else []),
                      *(["--rotation-speed", str(follow["rotation_speed_deg"])] if "rotation_speed_deg" in follow else []),
                      *(["--rotation-alpha", str(follow["rotation_alpha"])] if "rotation_alpha" in follow else []),
                      *(["--wrist-joint-speed", str(follow["wrist_joint_speed"])] if "wrist_joint_speed" in follow else []),
                      "--max-joint-speed", str(follow["max_joint_speed"]), "--radius", str(follow["radius"]),
                      "--scale", str(follow["scale"]), "--joint-box", str(follow["joint_box"]),
                      "--camera", arg["camera"], *(["--lateral-only"] if follow.get("lateral_only") else [])]
        if "hand_gap" in cfg:       # keep each flange hand_gap / 2 from the middle between the bases
            inner = (cfg["base_distance"] - cfg["hand_gap"]) / 2.0
            follow_cmd += ["--y-range", *(("-1.0", str(inner)) if side == "right" else (str(-inner), "1.0"))]
        follow_cmd += ["--q0-from-robot"] if real_arms else ["--q0", *(str(v) for v in cfg["home_q"][side])]
        actions += [
            Node(package="tf2_ros", executable="static_transform_publisher", name=f"world_to_{side}_arm",
                 output="log",
                 arguments=["--x", x, "--y", y, "--z", z, "--roll", roll, "--pitch", pitch, "--yaw", yaw,
                            "--frame-id", "world", "--child-frame-id", f"{side}/arm/world"]),
            Node(package="robot_state_publisher", executable="robot_state_publisher",
                 namespace=f"{side}/arm", output="log",
                 parameters=[{"robot_description": arm_urdf, "frame_prefix": f"{side}/arm/"}]),
            ExecuteProcess(name=f"arm_follow_{side}", cmd=[*follow_cmd, "--ros-args", "-r", f"__ns:=/{side}", *arm_out],
                           output="screen"),
            Node(package="tf2_ros", executable="static_transform_publisher", name=f"{side}_flange_to_hand",
                 output="log",
                 arguments=[*sum(([f"--{k}", str(v)] for k, v in zip(("x", "y", "z"), layout["hand_mount_xyz"])), []),
                            *sum(([f"--{k}", str(v)] for k, v in zip(("roll", "pitch", "yaw"), layout["hand_mount_rpy"])), []),
                            "--frame-id", f"{side}/arm/link_eef", "--child-frame-id", f"{side}/base_link"]),
            IncludeLaunchDescription(
                str(hand_repo / "launch" / "allegro_hand_bringup.launch.py"),
                launch_arguments={
                    "hardware": "hardware" if hand_real else "mock_components", "hand": side, "rviz": "false",
                    **({"descriptor": f"modbus_tcp:{hand_ips[side]}:502"} if hand_real else {}),
                    "namespace": side, "frame_prefix": f"{side}/", "world_tf": "false",
                    "joint_states_topic": "allegro/joint_states_urdf",
                }.items(),
            ),
            ExecuteProcess(name=f"retarget_{side}",
                           cmd=[retarget_python, str(REPO / "hand" / f"retarget_node_{os.environ.get('RETARGET_NODE', 'ego_v5')}.py"),
                                "--hand", side, "--no-undo-mirror", "--quiet",
                                "--smooth", str(cfg["hand"].get("smooth", 5)),
                                "--input-ema", str(cfg["hand"].get("input_ema", 0.3)),
                                "--alpha", str(cfg["hand"].get("output_alpha", 0.25)),
                                *(["--scaling", str(cfg["hand"]["scaling"])] if "scaling" in cfg["hand"] else []),
                                "--ros-args", "-r", f"__ns:=/{side}", *hand_out],
                           output="screen"),
            ExecuteProcess(name=f"hand_bridge_{side}",
                           cmd=[hand_python, str(REPO / "hand" / "hand_bridge_node_v2.py"),
                                "--mode", "real" if hand_real else "sim", "--hand", side,
                                "--alpha", str(cfg["hand"]["alpha"]),
                                "--max-joint-speed", str(cfg["hand"]["max_joint_speed"]),
                                "--hand-repo", str(hand_repo),
                                "--ros-args", "-r", f"__ns:=/{side}", "--log-level", "warn"],
                           output="screen"),
        ]
        if real_arms:
            bridge_duration = "86400" if float(arg["duration"]) <= 0 else arg["duration"]
            bridges.append(ExecuteProcess(
                name=f"xarm_bridge_{side}",
                cmd=[arm_python, str(REPO / "arm" / ("xarm_bridge_node_v4.py" if "wrist_joint_speed" in cfg["bridge"]
                                                       else "xarm_bridge_node_v3.py")), "--side", side,
                     *(["--wrist-joint-speed", str(cfg["bridge"]["wrist_joint_speed"])]
                       if "wrist_joint_speed" in cfg["bridge"] else []),
                     *(["--enable"] if arg["arms"] == "true" else []), "--duration", bridge_duration,
                     "--max-joint-speed", str(cfg["bridge"]["max_joint_speed"]),
                     "--max-excursion", str(cfg["bridge"]["max_excursion"]), "--ros-args", "-r", f"__ns:=/{side}"],
                output="screen"))
    actions += bridges
    for bridge in bridges:
        actions.append(RegisterEventHandler(OnProcessExit(
            target_action=bridge, on_exit=[EmitEvent(event=Shutdown(reason=f"{bridge.name} stopped"))])))
    if not bridges and float(arg["duration"]) > 0:
        actions.append(TimerAction(period=float(arg["duration"]),
                                   actions=[EmitEvent(event=Shutdown(reason="duration over"))]))

    banner = (f"ARMS {dict(sim='SIM', dry='DRY RUN', true='MOVING')[arg['arms']]}"
              f" / HANDS {'REAL: ' + arg['hands'].upper() if real_hands else 'SIM'}")
    if arg["sides"] not in ("position", "tracked"):
        raise RuntimeError("sides must be position or tracked")
    node = "demo_tracker_node_v4.py" if arg["sides"] == "tracked" else "demo_tracker_node_v3.py"
    split = None
    if arg["big"] == "true":      # large picture with large text, for an operator who stands
        node = "demo_tracker_node_v5.py"
        if arg["rviz"] == "true":  # the picture on the left half of the screen, RViz on the right half
            m = re.search(r"primary (\d+)x(\d+)\+(\d+)\+(\d+)", subprocess.run(["xrandr"], capture_output=True, text=True).stdout)
            if m:
                sw, sh, sx, sy = (int(v) for v in m.groups())
                split = (f"{sx},{sy},{sw // 2},{sh}", f"{sw // 2}x{sh}+{sx + sw // 2}+{sy}")
    vision = [vision_python, str(REPO / "demo" / node), "--source", arg["source"],
              *(["--sides", arg["sides"]] if arg["big"] == "true" else []),
              *(["--window", split[0]] if split else []),
              *(["--view", "ego", "--depth", "--fusion", "v3"] if arg["depth"] == "true" else ["--view", "front"]),
              "--banner", banner]
    if arg["gpu"] == "true":
        vision.append("--gpu")
    actions.append(ExecuteProcess(name="hand_tracker", cmd=vision, output="screen"))

    if show:
        actions.append(ExecuteProcess(
            name="rps_show",
            cmd=[vision_python, str(REPO / "show" / "rps_node.py"), "--mode", arg["rps_mode"],
                 "--joint-box", str(cfg["bridge"]["max_excursion"]),
                 *(["--auto-start", arg["rps_auto_start"]] if arg["rps_auto_start"] else []),
                 *(["--no-window"] if arg["rps_window"] != "true" else [])],
            output="screen"))

    if arg["rviz"] == "true":
        actions.append(Node(package="rviz2", executable="rviz2", output="log",
                            arguments=["-d", str(REPO / "config" / ("demo_big.rviz" if split else "demo.rviz")),
                                       *(["-qwindowgeometry", split[1]] if split else [])]))
        if split:                 # the window manager ignores the position RViz asks for
            size, x, y = split[1].split("+")
            actions.append(ExecuteProcess(name="place_rviz", output="log",
                                          cmd=["python3", str(REPO / "tools" / "place_window.py"), "RViz", x, y, *size.split("x")]))
            actions.append(ExecuteProcess(name="place_picture", output="log",
                                          cmd=["python3", str(REPO / "tools" / "place_window.py"), "teleop", *split[0].split(",")]))
    return actions


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([
        DeclareLaunchArgument("arms", default_value="sim", description="sim, dry (read the real arms) or true (move them)"),
        DeclareLaunchArgument("hands", default_value="mock", description="mock, left, right or both: the real hands"),
        DeclareLaunchArgument("source", default_value="realsense", description="'realsense' or clip:<dir>"),
        DeclareLaunchArgument("big", default_value="false",
                              description="true: full-screen operator picture with large text (demo_tracker_node_v5.py)"),
        DeclareLaunchArgument("depth", default_value="true",
                              description="false: colour only, for a camera that faces the operator (USB 2 is enough)"),
        DeclareLaunchArgument("camera", default_value=str(REPO / "config" / "ego_camera.yaml"),
                              description="ego camera YAML with R_CB (tools/measure_camera_tilt.py)"),
        DeclareLaunchArgument("duration", default_value="60", description="s; everything stops then"),
        DeclareLaunchArgument("gpu", default_value="true", description="MediaPipe on the NVIDIA GPU"),
        DeclareLaunchArgument("rviz", default_value="true", description="open RViz"),
        DeclareLaunchArgument("config", default_value=str(REPO / "config" / "teleop_real.yaml"),
                              description="settings YAML (config/teleop_real.yaml, config/teleop_same_15cm.yaml)"),
        DeclareLaunchArgument("arm_speed", default_value="", description="rad/s; overrides the config"),
        DeclareLaunchArgument("sides", default_value="position",
                              description="left/right by position in the picture, or tracked: by the hand's label, kept by tracking"),
        DeclareLaunchArgument("show", default_value="none", description="none, or rps: rock-paper-scissors"),
        DeclareLaunchArgument("rps_mode", default_value="fair", description="fair or reader"),
        DeclareLaunchArgument("rps_window", default_value="true", description="the scoreboard window"),
        DeclareLaunchArgument("rps_auto_start", default_value="", description="s after the first hand (tests)"),
        DeclareLaunchArgument("hand_repo",
                              default_value=os.environ.get("ALLEGRO_TELEOP_DIR", "~/allegro_vision_teleop"),
                              description="the allegro_vision_teleop checkout"),
        OpaqueFunction(function=_setup),
    ])
