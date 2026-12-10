#!/usr/bin/env python3
"""
xarm_bridge_node_v4.py — xarm_bridge_node_v3.py with its own speed cap for the wrist joints.

  --wrist-joint-speed W   rad/s for joints 5-7 (the rest keep --max-joint-speed)

The three wrist joints must turn faster than the others for the EEF to keep up with a hand that
turns (tools/run_clip_sim.sh on ego_turns2: at 0.3 rad/s the EEF turns at most 34 deg/s). A step
that is too large for any joint is scaled down as a whole, as in v3, so the path's shape is kept.
Everything else (dry run by default, the excursion box, holding on stale commands) is v3's.

Usage (with .venv-arm; launch/teleop_real_v2.launch.py starts it when the config has
bridge.wrist_joint_speed):
    arm/xarm_bridge_node_v4.py --side left --duration 60 --wrist-joint-speed 0.6 --ros-args -r __ns:=/left
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arm import xarm_bridge_node_v3 as v3  # noqa: E402


def limited_step(step: np.ndarray, max_step: np.ndarray) -> tuple[np.ndarray, bool]:
    """`step` scaled down as a whole until no joint exceeds its `max_step`; and whether it was."""
    ratio = float((np.abs(step) / max_step).max())
    return (step / ratio, True) if ratio > 1.0 else (step, False)


def main() -> None:
    wrist = None
    if "--wrist-joint-speed" in sys.argv:
        i = sys.argv.index("--wrist-joint-speed")
        wrist = float(sys.argv[i + 1])
        del sys.argv[i:i + 2]

    class XArmBridgeNode(v3.XArmBridgeNode):
        def __init__(self, *a, **k) -> None:
            super().__init__(*a, **k)
            self.max_steps = np.full(7, self.max_step)
            if wrist is not None:
                self.max_steps[4:7] = wrist * self.dt
                self.get_logger().info(f"wrist joints 5-7 <= {wrist:.2f} rad/s")

        def _tick(self) -> None:                      # v3's, with the step limited per joint
            self._publish(self._pub, is_real=True)
            self._publish(self._pub_target, is_real=False)
            if self.arm.error_code != 0:
                raise RuntimeError(f"controller error {self.arm.error_code}; stopping")
            if self.command is None or time.monotonic() - self.command_time > self.stale_after:
                self.held += 1
                return
            if np.abs(self.command - self.q0).max() > self.max_excursion:
                self.outside += 1
                return
            step, clipped = limited_step(self.command - self.q_sent, self.max_steps)
            self.clipped += clipped
            self.q_sent = self.q_sent + step
            if self.enable:
                ret = self.arm.set_servo_angle_j(self.q_sent.tolist(), is_radian=True)
                if ret != 0:
                    raise RuntimeError(f"set_servo_angle_j returned {ret}; stopping")
            self.sent += 1

    v3.XArmBridgeNode = XArmBridgeNode
    v3.main()


if __name__ == "__main__":
    main()
