"""Bring each arm from the known HOME to the audience pose, with operator approval."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from xarm.wrapper import XArmAPI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from robot_connections import require_free_arms


def read_joints(address):
    arm = XArmAPI(address, is_radian=False)
    try:
        status, q = arm.get_servo_angle(is_radian=False, is_real=True)
        state_rc, state = arm.get_state()
        error_rc, faults = arm.get_err_warn_code()
        if status or state_rc or error_rc or faults[0] or state not in (0, 2):
            raise SystemExit(f"Arm state={state}, faults={faults}, read codes={status,state_rc,error_rc}. Check controller.")
        joints = np.array(q[:7], dtype=float)
        if joints.shape != (7,) or not np.isfinite(joints).all():
            raise SystemExit("Invalid joint feedback.")
        return joints
    finally:
        arm.disconnect()


def close_to(q, pose):
    return np.max(np.abs(q - pose)) <= 2.0


def main():
    config = ROOT / "config"
    addresses = yaml.safe_load((config / "robots.local.yaml").read_text())["xarm"]
    home, raised = [yaml.safe_load((config / name).read_text())["home_q"]
                    for name in ("teleop_same_15cm.yaml", "teleop_audience.yaml")]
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
        print(f"{side} arm · HOME → audience · 5 deg/s\n"
              f"  from {q.round(1).tolist()}\n  to   {target.round(1).tolist()}", flush=True)
        answer = input(f"Check table, cables, swept space and E-stop. Type 'raise {side}' to move: ")
        if answer.strip() != f"raise {side}":
            raise SystemExit("Staging cancelled.")
        require_free_arms()
        subprocess.run([sys.executable, str(ROOT / "tools/move_joints.py"), "--side", side,
                        "--expect", *map(str, start), "--target", *map(str, target),
                        "--speed", "5", "--enable"], check=True)
        if not close_to(read_joints(addresses[side]), target):
            raise SystemExit(f"{side} did not reach the audience pose.")
    print("Both arms staged. Check the palms visually before enabling the hands.", flush=True)


if __name__ == "__main__":
    main()
