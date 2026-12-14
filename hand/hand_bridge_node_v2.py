#!/usr/bin/env python3
"""
hand_bridge_node_v2.py — hand/hand_bridge_node.py with per-side URDF joint-limit clamping.

Fixes two issues observed in show_follow_real_20261210_163632_302403:
  1. Right hand emitted 772 out-of-limit commands at startup because the relaxed physical hand
     hung past URDF upper/lower stops (e.g. joint11 = 1.89 > 1.571 rad) and v1 initialized
     `_sent` from those raw encoder readings without clamping commands into URDF limits.
  2. `allegro_vision_teleop/safety_utils.py` has inverted abduction limits for the left hand
     (`joint10/30/40`), whereas `<hand_repo>/urdf/allegro_hand_v6_left.urdf` carries the
     hardware-verified limits. This node reads limits directly from the hand's URDF.

Same topics, speed cap, measured start, and EMA as hand_bridge_node.py; the hand repo is untouched.
"""
from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

CONTROLLER_JOINT_ORDER: tuple[str, ...] = tuple(
    f"joint{f}{j}" for f in range(5) for j in range(4)
)


def load_urdf_joint_limits(hand_repo: Path, hand_side: str) -> tuple[np.ndarray, np.ndarray]:
    """Read (lo, hi) 20-DOF arrays in CONTROLLER_JOINT_ORDER from urdf/allegro_hand_v6_<side>.urdf."""
    urdf_path = Path(hand_repo) / "urdf" / f"allegro_hand_v6_{hand_side.lower()}.urdf"
    root = ET.parse(urdf_path).getroot()
    table: dict[str, tuple[float, float]] = {}
    for joint in root.findall("joint"):
        name = (joint.get("name") or "").removeprefix("ah_")
        lim = joint.find("limit")
        if name in CONTROLLER_JOINT_ORDER and lim is not None:
            table[name] = (float(lim.get("lower")), float(lim.get("upper")))
    missing = [j for j in CONTROLLER_JOINT_ORDER if j not in table]
    if missing:
        raise RuntimeError(f"{urdf_path} missing limits for {missing}")
    lo = np.array([table[j][0] for j in CONTROLLER_JOINT_ORDER], dtype=np.float64)
    hi = np.array([table[j][1] for j in CONTROLLER_JOINT_ORDER], dtype=np.float64)
    # Prevent four-finger flexion joints (joint{1..4}{1..3}) from commanding backward
    # hyper-extension (< 0.0 rad) into mechanical stops, which caused -200 mA Overload (0x0001)
    # and motor heating on left hand FW 0x0103 (joint33 cmd=-0.175 vs stop=-0.011 rad).
    for idx, name in enumerate(CONTROLLER_JOINT_ORDER):
        if name[5] in "1234" and name[6] in "123":
            lo[idx] = max(lo[idx], 0.0)
    return lo, hi


def clamp_and_step(
    q_sent: np.ndarray,
    q_target: np.ndarray,
    max_step: float,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Move q_sent toward clamped q_target by at most max_step, and keep output within [lo, hi]."""
    goal = np.clip(q_target, lo, hi)
    stepped = q_sent + np.clip(goal - q_sent, -max_step, max_step)
    return np.clip(stepped, lo, hi)


def main() -> None:
    import rclpy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hand", choices=["left", "right"], required=True)
    p.add_argument("--mode", choices=["real", "sim"], default="real")
    p.add_argument("--alpha", type=float, default=0.25, help="EMA factor per tick (default 0.25)")
    p.add_argument("--rate", type=float, default=100.0)
    p.add_argument("--max-joint-speed", type=float, default=3.0, help="rad/s, every joint (default 3)")
    p.add_argument("--left-mcp-offset", type=float, default=0.0, help="see sim_bridge_node.py; 0 for the lab's hand")
    p.add_argument(
        "--hand-repo",
        type=Path,
        default=Path(os.environ.get("ALLEGRO_TELEOP_DIR", "~/allegro_vision_teleop")).expanduser(),
    )
    args, _ = p.parse_known_args()

    lo, hi = load_urdf_joint_limits(args.hand_repo, args.hand)

    sys.path.insert(0, str(args.hand_repo))
    import sim_bridge_node as base  # noqa: E402
    from safety_utils import N_JOINTS  # noqa: E402

    class HandBridgeNodeV2(base.SimBridgeNode):
        def __init__(self) -> None:
            super().__init__(
                alpha=args.alpha,
                rate=args.rate,
                mode=args.mode,
                hand_side=args.hand,
                left_mcp_offset=args.left_mcp_offset,
            )
            self._lo, self._hi = lo, hi
            self._max_step = args.max_joint_speed / args.rate
            self._sent: np.ndarray | None = None
            self._latest_target = None
            self._filtered_angles = None
            self.get_logger().warn(
                f"v2 URDF-clamped bridge: speed cap {args.max_joint_speed:.1f} rad/s; waiting for joint_states"
            )

        def _target_joints_callback(self, msg: Float64MultiArray) -> None:
            if len(msg.data) != N_JOINTS:
                return
            self._latest_target = np.clip(np.asarray(msg.data, dtype=np.float64), self._lo, self._hi)

        def _joint_states_callback(self, msg: JointState) -> None:
            super()._joint_states_callback(msg)
            if self._sent is None:
                q = {n.removeprefix("ah_"): v for n, v in zip(msg.name, msg.position)}
                if all(j in q for j in CONTROLLER_JOINT_ORDER):
                    raw = np.array([q[j] for j in CONTROLLER_JOINT_ORDER], dtype=np.float64)
                    # Clamp initial command into URDF limits so relaxed hanging fingers never emit
                    # out-of-limit targets while waiting for the first vision frame.
                    self._sent = np.clip(raw, self._lo, self._hi)
                    self._filtered_angles = self._sent.copy()
                    self.get_logger().warn(
                        f"start from measured joints (clamped to URDF): {np.round(self._sent, 2).tolist()}"
                    )

        def _control_loop_tick(self) -> None:
            if self._sent is None:
                return
            if self._latest_target is not None:
                self._filtered_angles = np.clip(
                    self.alpha * self._latest_target + (1.0 - self.alpha) * self._filtered_angles,
                    self._lo,
                    self._hi,
                )
            self._sent = clamp_and_step(self._sent, self._filtered_angles, self._max_step, self._lo, self._hi)
            cmd = self._sent.copy()
            if self.mode == "real" and self.hand_side == "left" and self.left_mcp_offset:
                cmd[list(base.LEFT_MCP_JOINT_INDICES)] += self.left_mcp_offset
            self._pub.publish(Float64MultiArray(data=cmd.tolist()))
            self._seq += 1

    assert N_JOINTS == 20
    rclpy.init()
    node = HandBridgeNodeV2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
