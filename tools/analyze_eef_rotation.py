#!/usr/bin/env python3
"""
analyze_eef_rotation.py — how smoothly the commanded EEF turns in a run (tools/record_run_v3.py).

Per side, from the arm commands through forward kinematics: the EEF's angular speed, its change
between 0.1 s windows (a jerk shows as a large change), how far it turned from the start, and
the speed of the three wrist joints. For comparing wrist-rotation settings on the same clip
(tools/run_clip_sim.sh).

Usage (with .venv-arm):
    tools/analyze_eef_rotation.py data/runs/<tag>/record.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arm.ik_v2 import DiffIK  # noqa: E402


def main() -> None:
    rows = {"left": [], "right": []}
    for r in csv.reader(open(sys.argv[1])):
        if r and r[0] in ("left_cmd", "right_cmd"):
            rows[r[0][:-4]].append([float(v) for v in r[1:9]])
    for side, data in rows.items():
        if len(data) < 50:
            continue
        a = np.array(data)
        t, q = a[:, 0], a[:, 1:8]
        ik = DiffIK(q_rest=q[0])
        keep = np.arange(0, len(t), 10)                       # 0.1 s windows of the 100 Hz commands
        R = Rotation.from_matrix(np.array([ik.fk(q[i])[1] for i in keep]))
        dt = np.diff(t[keep])
        speed = np.degrees((R[1:] * R[:-1].inv()).magnitude()) / dt
        change = np.abs(np.diff(speed))
        away = np.degrees((R * R[0].inv()).magnitude())
        joint = np.degrees(np.abs(np.diff(q[keep][:, 4:7], axis=0)) / dt[:, None])
        print(f"== {side}: EEF angular speed deg/s p50/p95/max [{np.percentile(speed, 50):.0f}, {np.percentile(speed, 95):.0f}, {speed.max():.0f}]"
              f"  change per 0.1 s p95/max [{np.percentile(change, 95):.0f}, {change.max():.0f}]")
        print(f"   turned from the start deg p50/p95/max [{np.percentile(away, 50):.0f}, {np.percentile(away, 95):.0f}, {away.max():.0f}]"
              f"  wrist joints 5-7 speed deg/s p95 {np.percentile(joint, 95, axis=0).round(0).tolist()} max {joint.max(axis=0).round(0).tolist()}")


if __name__ == "__main__":
    main()
