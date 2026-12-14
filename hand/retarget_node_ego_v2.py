"""DexPilot with local thumb/index pad-distance refinement on the left hand."""
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hand.retarget_node_ego import node
from safety_utils import get_joint_limits


class PinchRetargeter(node.VisionDexPilotRetargeter):
    def __call__(self, landmarks, metric=True):
        q = super().__call__(landmarks, metric)
        if self.hand_side != "left" or not metric:
            return q
        points = np.asarray(landmarks).reshape(21, 3)
        gap = np.linalg.norm(points[4] - points[8])
        spec = self.model.spec
        weight = np.clip((spec.project_dist - gap) / 0.012, 0, 1)
        if not weight:
            return q
        robot = self.model.robot
        # The controller and robot wrapper order are checked at construction in the base pipeline.
        thumb, index = (robot.get_link_index(k) for k in ("thumb_tip", "index_tip"))
        robot.compute_forward_kinematics(q)
        a, b = robot.get_link_pose(thumb), robot.get_link_pose(index)
        delta = a[:3, 3] - b[:3, 3]
        distance = np.linalg.norm(delta)
        target = spec.pinch_distance + 0.001
        if distance <= target:
            return q
        # Distance gradient in the world frame; use only thumb/index joints.
        jt = a[:3, :3] @ robot.compute_single_link_local_jacobian(q, thumb)[:3, :8]
        ji = b[:3, :3] @ robot.compute_single_link_local_jacobian(q, index)[:3, :8]
        gradient = (delta / distance) @ (jt - ji)
        step = -weight * (distance - target) * gradient / (gradient @ gradient + 0.012**2)
        step *= min(1.0, 0.20 / max(np.max(np.abs(step)), 1e-9))
        bounds = get_joint_limits("left")
        lo, hi = np.array([bounds[j] for j in self.joint_order[:8]]).T
        for fraction in (1.0, 0.5, 0.25):
            candidate = q.copy()
            candidate[:8] = np.clip(q[:8] + fraction * step, lo, hi)
            robot.compute_forward_kinematics(candidate)
            separation = np.linalg.norm(robot.get_link_pose(thumb)[:3, 3] - robot.get_link_pose(index)[:3, 3])
            if target <= separation < distance:
                return candidate
        return q


if __name__ == "__main__":
    node.VisionDexPilotRetargeter = PinchRetargeter
    node.main()
