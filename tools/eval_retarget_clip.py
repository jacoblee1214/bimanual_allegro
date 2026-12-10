#!/usr/bin/env python3
"""
eval_retarget_clip.py — does the robot hand do what the human hand does? On a recorded clip.

Runs the hand repo's DexPilot retargeter (the one retargeting_node_v3.py runs, with the launch's
--no-undo-mirror) on the landmarks of tools/extract_clip_hands.py and compares, per finger:

  human   how open the finger is: fingertip-to-wrist over knuckle-to-wrist distance
  robot   how bent the finger is: the sum of its flexion joints (joints x1-x3; thumb 02-03)

A finger that follows has a strong negative correlation (open hand, straight robot finger) and
uses a good part of the joints' range between the human's open and closed hand. Also printed:
the chirality check (is a left hand's shape reaching the left model), the measured scaling, and
how much the joints move from frame to frame while the human hand is open and still.

Usage (with the hand repo's .venv-retarget):
    ~/allegro_vision_teleop/.venv-retarget/bin/python tools/eval_retarget_clip.py data/results/hands_fixed_grasp.npz [--plain]
"""
import os
import sys
from pathlib import Path

import numpy as np

HAND_REPO = Path(os.environ.get("ALLEGRO_TELEOP_DIR", Path.home() / "allegro_vision_teleop"))
sys.path.insert(0, str(HAND_REPO))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dexpilot_retarget import VisionDexPilotRetargeter  # noqa: E402
from hand.retarget_guards import guarded  # noqa: E402

#: name, fingertip, knuckle landmark; the robot's flexion joints (indices in CONTROLLER_JOINT_ORDER)
FINGERS = (("thumb", 4, 2, (2, 3)), ("index", 8, 5, (5, 6, 7)), ("middle", 12, 9, (9, 10, 11)),
           ("ring", 16, 13, (13, 14, 15)), ("little", 20, 17, (17, 18, 19)))


def main() -> None:
    data = np.load(sys.argv[1], allow_pickle=True)
    if "--plain" not in sys.argv:                              # as the launch runs it: hand/retarget_node_ego.py
        guarded()
    for side in ("left", "right"):
        world = data[side]
        seen = np.isfinite(world[:, 0, 0])
        if seen.sum() < 100:
            print(f"== {side}: seen in {int(seen.sum())} frames only")
            continue
        retargeter = VisionDexPilotRetargeter(hand_side=side, undo_mirror=False, scaling=1.65)
        q = np.array([retargeter(w.reshape(-1), metric=True) for w in world[seen]])
        w = world[seen]
        note = retargeter.chirality_note()
        print(f"== {side}: {int(seen.sum())}/{len(seen)} frames; scaling {retargeter.scaling_factor:.2f}; "
              f"chirality {'ok' if note is None else 'WRONG: ' + note[:90]}")
        opens = []
        for name, tip, knuckle, joints in FINGERS:
            human = np.linalg.norm(w[:, tip] - w[:, 0], axis=1) / np.linalg.norm(w[:, knuckle] - w[:, 0], axis=1)
            robot = np.degrees(q[:, joints].sum(axis=1))
            lo, hi = np.percentile(human, [10, 90])
            closed, opened = robot[human <= lo].mean(), robot[human >= hi].mean()
            opens.append(human >= hi)
            print(f"   {name:6s} human open {lo:.2f}..{hi:.2f}   robot bend when open {opened:5.0f} deg, when closed {closed:5.0f} deg"
                  f"   correlation {np.corrcoef(human, robot)[0, 1]:+.2f}")
        still = np.all(opens[1:4], axis=0)                     # index, middle, ring all open
        if still.sum() > 20:
            idx = np.where(still[1:] & still[:-1])[0]
            step = np.degrees(np.abs(q[idx + 1] - q[idx]))
            print(f"   open hand, {len(idx)} frame pairs: joint change per frame p50/p95/max "
                  f"{np.percentile(step, 50):.1f}/{np.percentile(step, 95):.1f}/{step.max():.1f} deg")


if __name__ == "__main__":
    main()
