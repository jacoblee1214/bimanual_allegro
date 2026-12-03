#!/usr/bin/env python3
"""
record_ego_cross_v2.py — record_ego_cross.py, shorter, and every phase is spoken (Korean).

For docs/14_left_right.md, with the camera fixed above the head. Camera only: no robot.

  5 s  ready   both hands in view, apart, palms down
  5 s  apart   both hands apart, moving a little
 12 s  cross   cross both arms, hold, uncross; 3 times
  9 s  r_over  left hand still; right hand to the far left and back, 2 times
  9 s  l_over  right hand still; left hand to the far right and back, 2 times

Usage (with .venv-vision):
    tools/record_ego_cross_v2.py [--name ego_cross2]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spoken_phases import run  # noqa: E402

PHASES = (("ready", 5.0, "get ready: BOTH hands apart, palms DOWN"),
          ("apart", 5.0, "BOTH hands apart, move a little"),
          ("cross", 12.0, "CROSS both arms, hold, uncross: 3 times"),
          ("r_over", 9.0, "LEFT still. RIGHT hand to the far LEFT and back, 2 times"),
          ("l_over", 9.0, "RIGHT still. LEFT hand to the far RIGHT and back, 2 times"))
SPEECH = {"ready": "준비. 양손을 벌리고 손바닥을 아래로 해서 카메라에 보여 주세요.",
          "apart": "양손을 벌린 채로 조금씩 움직이세요.",
          "cross": "양팔을 교차하고, 잠깐 멈췄다가 푸세요. 세 번 반복합니다.",
          "r_over": "왼손은 가만히 두고, 오른손만 왼쪽 끝까지 갔다 오세요. 두 번.",
          "l_over": "오른손은 가만히 두고, 왼손만 오른쪽 끝까지 갔다 오세요. 두 번."}

if __name__ == "__main__":
    run(PHASES, SPEECH, "ego_cross2", __doc__)
