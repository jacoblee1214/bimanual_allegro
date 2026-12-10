#!/usr/bin/env python3
"""
retarget_node_ego.py — the hand repo's retargeting_node_v3.py, with the thumb started on the palm side.

Same node, same options, same topics; the hand repo is not touched.

DexPilot solves each frame from the one before. After a reset (the hand lost for 0.3 s) it starts
from a pose with the thumb's swing joint (joint01) at 0, from where the solver sometimes goes the
wrong way: thumb behind the hand, its last two joints on their limits, and every later frame
starts from there. In the live run b5 the left thumb sat at +80 deg for 20 s. Measured on the
fixed_grasp clip: 7.6% (left) and 3.8% (right) of cold starts end on the wrong side; started at
-70 deg, 0%. Normal solutions are -95..-43 deg. A solution that still comes out positive is
solved again from the seeded start.

Tried and left out: reflecting keypoints that MediaPipe returns with the depth inverted. It
repaired a clip inverted on purpose, but on the clips as recorded it changed nothing for the
better and doubled the left hand's jitter.

Usage (with the hand repo's .venv-retarget; the launch does this):
    hand/retarget_node_ego.py --hand left --no-undo-mirror --ros-args -r __ns:=/left
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HAND_REPO = Path(os.environ.get("ALLEGRO_TELEOP_DIR", Path.home() / "allegro_vision_teleop"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HAND_REPO))

import retargeting_node_v3 as node  # noqa: E402
from hand.retarget_guards import guarded  # noqa: E402

guarded()

if __name__ == "__main__":
    node.main()
