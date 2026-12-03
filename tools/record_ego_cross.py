#!/usr/bin/env python3
"""
record_ego_cross.py — tools/record_ego_depth.py with phases where the hands cross sides.

For choosing how left and right are told apart (docs/14_left_right.md). The ego tracker goes by
where a hand is in the picture (vision/handedness_ego.py), which is wrong as soon as a hand
crosses the middle; MediaPipe's own label was right 96 to 100 % of the time on the clip
ego_turns2 but still wrong about once a second. This clip has the cases that separate the
two, with the truth known from the script: which hand moves, and where.
Camera only: no ROS, no robot.

  4 s  ready     both hands in view, apart, palms down
  5 s  apart     both hands apart, moving a little
  9 s  r_over    LEFT hand still; RIGHT hand slowly to the far left and back, 2 times
  9 s  l_over    RIGHT hand still; LEFT hand slowly to the far right and back, 2 times
 10 s  cross     cross both arms, hold 2 s, uncross; 3 times
  8 s  r_only    RIGHT hand alone (left hand out of view), across the whole picture and back
  8 s  l_only    LEFT hand alone (right hand out of view), across the whole picture and back
  7 s  together  bring the hands together until they touch, then apart; 3 times

Same files as record_ego_depth.py, in data/clips/<name>/ (default name: ego_cross).

Usage (with .venv-vision):
    tools/record_ego_cross.py [--name ego_cross]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_ego_depth as base  # noqa: E402

PHASES = (("ready", 4.0, "get ready: BOTH hands apart, palms DOWN"),
          ("apart", 5.0, "BOTH hands apart, move a little"),
          ("r_over", 9.0, "LEFT still. RIGHT hand to the far LEFT and back, 2 times"),
          ("l_over", 9.0, "RIGHT still. LEFT hand to the far RIGHT and back, 2 times"),
          ("cross", 10.0, "CROSS both arms, hold, uncross: 3 times"),
          ("r_only", 8.0, "RIGHT hand ONLY (hide left): across the picture and back"),
          ("l_only", 8.0, "LEFT hand ONLY (hide right): across the picture and back"),
          ("together", 7.0, "hands TOGETHER until they touch, apart: 3 times"))

if __name__ == "__main__":
    base.PHASES = PHASES
    base.__doc__ = __doc__
    if "--name" not in sys.argv:
        sys.argv += ["--name", "ego_cross"]
    base.main()
