#!/usr/bin/env python3
"""
retarget_node_ego_v5.py — hand/retarget_node_ego_v4.py with the pinch refinement on both hands.

v2 added a thumb/index pad-distance refinement after DexPilot: when the operator's thumb and index
tips come within project_dist, only the robot's thumb and index joints are stepped until the
pads meet. v2 applied it to the left hand only. Over the real show runs of 2026-12-10 the right
hand's pads stayed 1.5-6.0 mm apart in the operator's pinches (tools/eval_show_pinch.py), the
left hand's 0.9-4.9 mm with the refinement. v5 runs the same refinement on the right hand too,
against the right hand's own joint limits; the left hand is unchanged (it is refined by v4's
parent class already).

Same node, options and topics as v4. launch/teleop_real_v4.launch.py runs it by default; RETARGET_NODE=ego_v4 goes back.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hand.retarget_node_ego_v4 import ArmInvariantPinchRetargeter, node  # noqa: F401 (patches as v4)
from safety_utils import get_joint_limits  # noqa: E402


def refine_pinch(retargeter, landmarks, q: np.ndarray, side: str) -> np.ndarray:
    """v2's refinement (hand/retarget_node_ego_v2.py), for either hand."""
    points = np.asarray(landmarks).reshape(21, 3)
    gap = np.linalg.norm(points[4] - points[8])
    spec = retargeter.model.spec
    weight = np.clip((spec.project_dist - gap) / 0.012, 0, 1)
    if not weight:
        return q
    robot = retargeter.model.robot
    thumb, index = (robot.get_link_index(k) for k in ("thumb_tip", "index_tip"))
    robot.compute_forward_kinematics(q)
    a, b = robot.get_link_pose(thumb), robot.get_link_pose(index)
    delta = a[:3, 3] - b[:3, 3]
    distance = np.linalg.norm(delta)
    target = spec.pinch_distance + 0.001
    if distance <= target:
        return q
    jt = a[:3, :3] @ robot.compute_single_link_local_jacobian(q, thumb)[:3, :8]
    ji = b[:3, :3] @ robot.compute_single_link_local_jacobian(q, index)[:3, :8]
    gradient = (delta / distance) @ (jt - ji)
    step = -weight * (distance - target) * gradient / (gradient @ gradient + 0.012**2)
    step *= min(1.0, 0.20 / max(np.max(np.abs(step)), 1e-9))
    bounds = get_joint_limits(side)
    lo, hi = np.array([bounds[j] for j in retargeter.joint_order[:8]]).T
    for fraction in (1.0, 0.5, 0.25):
        candidate = q.copy()
        candidate[:8] = np.clip(q[:8] + fraction * step, lo, hi)
        robot.compute_forward_kinematics(candidate)
        separation = np.linalg.norm(robot.get_link_pose(thumb)[:3, 3] - robot.get_link_pose(index)[:3, 3])
        if target <= separation < distance:
            return candidate
    return q


class BothHandsPinchRetargeter(ArmInvariantPinchRetargeter):
    def __call__(self, landmarks, metric=True):
        q = super().__call__(landmarks, metric)
        if self.hand_side != "right" or not metric:
            return q
        return refine_pinch(self, landmarks, q, "right")


if __name__ == "__main__":
    node.VisionDexPilotRetargeter = BothHandsPinchRetargeter
    node.main()
