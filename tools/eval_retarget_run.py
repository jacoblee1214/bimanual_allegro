#!/usr/bin/env python3
"""
eval_retarget_run.py — a live run's hands, scored from its record.csv: what the operator's fingers
did (the landmarks the retargeting got) against what the robot's fingers were told to do.

Per finger: how open the human finger was (fingertip-to-wrist over knuckle-to-wrist distance)
against the commanded bend (sum of the finger's flexion joints), as tools/eval_retarget_clip.py.
Also: how long the thumb's swing joint (joint01) was commanded positive, which is the thumb
behind the hand (hand/retarget_node_ego.py).

Usage (any venv with numpy):
    tools/eval_retarget_run.py data/runs/<tag>
"""
import csv
import sys
from pathlib import Path

import numpy as np

FINGERS = (("thumb", 4, 2, (2, 3)), ("index", 8, 5, (5, 6, 7)), ("middle", 12, 9, (9, 10, 11)),
           ("ring", 16, 13, (13, 14, 15)), ("little", 20, 17, (17, 18, 19)))


def main() -> None:
    rows = {}
    with open(Path(sys.argv[1]) / "record.csv") as f:
        for r in csv.reader(f):
            if r and r[0].endswith(("_landmarks", "_hand_cmd")):
                rows.setdefault(r[0], []).append([float(v) for v in r[1:]])
    for side in ("left", "right"):
        if f"{side}_landmarks" not in rows or f"{side}_hand_cmd" not in rows:
            print(f"== {side}: no landmarks or no hand commands in this run")
            continue
        lm, cmd = np.array(rows[f"{side}_landmarks"]), np.array(rows[f"{side}_hand_cmd"])
        w = lm[:, 1:].reshape(-1, 21, 3)
        q = cmd[np.searchsorted(cmd[:, 0], lm[:, 0] + 0.15).clip(0, len(cmd) - 1), 1:]   # the command 0.15 s later
        print(f"== {side}: {len(w)} frames with the hand; thumb behind the hand in "
              f"{100 * (cmd[:, 2] > 0.09).mean():.1f}% of commands")
        for name, tip, knuckle, joints in FINGERS:
            human = np.linalg.norm(w[:, tip] - w[:, 0], axis=1) / np.linalg.norm(w[:, knuckle] - w[:, 0], axis=1)
            robot = np.degrees(q[:, joints].sum(axis=1))
            lo, hi = np.percentile(human, [10, 90])
            print(f"   {name:6s} human open {lo:.2f}..{hi:.2f}   robot bend when open {robot[human >= hi].mean():5.0f} deg, "
                  f"when closed {robot[human <= lo].mean():5.0f} deg   correlation {np.corrcoef(human, robot)[0, 1]:+.2f}")


if __name__ == "__main__":
    main()
