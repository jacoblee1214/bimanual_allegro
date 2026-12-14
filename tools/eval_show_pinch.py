"""Compare modeled pad clearance with and without left pinch refinement on a recorded run."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hand.retarget_node_ego_v2 import PinchRetargeter, node
from safety_utils import get_joint_limits


def evaluate(path):
    data = list(csv.reader(path.open()))
    result = {}
    for side in ("left", "right"):
        rows = [row for row in data if row[0] == f"{side}_landmarks"]
        baseline, tuned = [cls(hand_side=side, scaling=1.65, undo_mirror=False, low_pass_alpha=.38)
                           for cls in (node.VisionDexPilotRetargeter, PinchRetargeter)]
        robot = tuned.model.robot
        assert list(robot.dof_joint_names) == tuned.joint_order
        ids = [robot.get_link_index(name) for name in ("thumb_tip", "index_tip")]
        bounds = get_joint_limits(side)
        limits = np.array([bounds[j] for j in tuned.joint_order]).T
        close, opened = [], []
        window, filtered, previous = [], None, 0.
        for _, t, *vals in rows:
            now = float(t)
            if now - previous > .3:
                window, filtered = [], None
                baseline.reset()
                tuned.reset()
            previous = now
            window = (window + [np.array(vals, float).reshape(21, 3)])[-3:]
            median = np.median(window, axis=0)
            filtered = median if filtered is None else .45*median + .55*filtered
            human_gap = np.linalg.norm(filtered[4] - filtered[8])
            distances = []
            for retargeter in (baseline, tuned):
                q = np.clip(retargeter(filtered), *limits)
                robot.compute_forward_kinematics(q)
                a, b = [robot.get_link_pose(i)[:3, 3] for i in ids]
                distances.append(1000 * (np.linalg.norm(a-b) - tuned.model.spec.pinch_distance))
            if human_gap < .025:
                close.append(distances)
            elif human_gap >= .03:
                opened.append(abs(distances[0] - distances[1]))
        result[side] = {"pinch_frames": len(close), "pad_clearance_median_mm_before_after":
                        np.median(close, axis=0).round(2).tolist() if close else None,
                        "open_max_change_mm": round(max(opened, default=0), 2)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.record), indent=2))
