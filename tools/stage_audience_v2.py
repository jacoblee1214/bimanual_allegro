#!/usr/bin/env python3
"""stage_audience_v2.py — tools/stage_audience.py that accepts clean xArm stop state (state=4, faults[0]=0).

After any real teleop run, xarm_bridge_node_v3/v4 leaves both xArm7 arms in state=4 (clean STOP,
error_code=0, faults=[0, 0]). tools/stage_audience.py rejected state=4, blocking staging right
after a teleop run. tools/move_joints.py resumes cleanly from state=4 via motion_enable + set_mode(0)
+ set_state(0). Keeps stage_audience.py untouched per AGENTS.md.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SAFE_IDLE_STATES = (0, 2, 4)


def is_safe_idle_state(status: int, state_rc: int, error_rc: int, faults, state: int) -> bool:
    """Return True when the arm is idle/stopped (state 0, 2, or 4) with zero controller errors."""
    err_code = int(faults[0]) if faults else 1
    return status == 0 and state_rc == 0 and error_rc == 0 and err_code == 0 and int(state) in SAFE_IDLE_STATES


def read_joints(address: str) -> np.ndarray:
    from xarm.wrapper import XArmAPI

    arm = XArmAPI(address, is_radian=False)
    try:
        status, q = arm.get_servo_angle(is_radian=False, is_real=True)
        state_rc, state = arm.get_state()
        error_rc, faults = arm.get_err_warn_code()
        if not is_safe_idle_state(status, state_rc, error_rc, faults, state):
            raise SystemExit(f"Arm state={state}, faults={faults}, read codes={status, state_rc, error_rc}. Check controller.")
        joints = np.array(q[:7], dtype=float)
        if joints.shape != (7,) or not np.isfinite(joints).all():
            raise SystemExit("Invalid joint feedback.")
        return joints
    finally:
        arm.disconnect()


def close_to(q: np.ndarray, pose: np.ndarray) -> bool:
    return bool(np.max(np.abs(q - pose)) <= 2.0)


def main() -> None:
    sys.path.insert(0, str(ROOT / "tools"))
    from robot_connections import require_free_arms  # noqa: E402

    config = ROOT / "config"
    addresses = yaml.safe_load((config / "robots.local.yaml").read_text())["xarm"]
    home, raised = [
        yaml.safe_load((config / name).read_text())["home_q"]
        for name in ("show_wrist_v2.yaml", "show_audience_v2.yaml")
    ]
    for side in ("left", "right"):
        q = read_joints(addresses[side])
        if not any(close_to(q, np.degrees(pose[side])) for pose in (home, raised)):
            raise SystemExit(f"{side} is outside the known start poses. Check the arm locally.")
    for side in ("left", "right"):
        q = read_joints(addresses[side])
        target = np.degrees(raised[side])
        if close_to(q, target):
            continue
        start = np.degrees(home[side])
        if not close_to(q, start):
            raise SystemExit(f"{side} moved before staging.")
        print(
            f"{side} arm · HOME → audience · 5 deg/s\n"
            f"  from {q.round(1).tolist()}\n  to   {target.round(1).tolist()}",
            flush=True,
        )
        answer = input(f"Check table, cables, swept space and E-stop. Type 'raise {side}' to move: ")
        if answer.strip() != f"raise {side}":
            raise SystemExit("Staging cancelled.")
        require_free_arms()
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/move_joints.py"),
                "--side",
                side,
                "--expect",
                *map(str, start),
                "--target",
                *map(str, target),
                "--speed",
                "5",
                "--enable",
            ],
            check=True,
        )
        if not close_to(read_joints(addresses[side]), target):
            raise SystemExit(f"{side} did not reach the audience pose.")
    print("Both arms staged. Check the palms visually before enabling the hands.", flush=True)


if __name__ == "__main__":
    main()
