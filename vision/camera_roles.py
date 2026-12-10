"""
camera_roles.py — which RealSense is which, when more than one is plugged in.

config/cameras.local.yaml (git-ignored, written by tools/setup_cameras.py):
    hand: "<serial>"     # looks at the operator's hands: the tracker, the tilt, the recorders
    stage: "<serial>"    # looks at the robot
    hand_yaw_deg: 0      # where the hand camera looks, from above, against the operator's forward:
                         # 0 over the head looking the same way, 180 in front looking back at them,
                         # 90 on their right looking left
Without the file, every tool opens the first camera it finds, as before.
"""
from __future__ import annotations

from pathlib import Path

import yaml

FILE = Path(__file__).resolve().parents[1] / "config" / "cameras.local.yaml"


def cameras() -> dict:
    return (yaml.safe_load(FILE.read_text()) or {}) if FILE.exists() else {}


def use(cfg, role: str = "hand") -> None:
    """Tie a pyrealsense2 config to the camera with this role, if roles are set."""
    serial = cameras().get(role)
    if serial:
        cfg.enable_device(str(serial))


def usb(role: str = "hand") -> str:
    """USB type of the camera with this role (the first camera without roles); 'none' if absent."""
    import pyrealsense2 as rs

    serial = cameras().get(role)
    for d in rs.context().query_devices():
        if not serial or d.get_info(rs.camera_info.serial_number) == str(serial):
            return d.get_info(rs.camera_info.usb_type_descriptor)
    return "none"
