#!/usr/bin/env python3
"""
record_ego_turns_v2.py — record_ego_turns.py with every phase spoken (Korean), and a grasp
phase with the palms down.

For docs/13_wrist_rotation.md, with the camera fixed above the head. Camera only: no robot.

  5 s  ready  both hands in view, palms down, fingers forward
  4 s  still  hold still
 10 s  bend   wrists up and down, slowly, 3 times (palms down)
 10 s  turn   hands left and right, slowly, 3 times (palms down)
 10 s  grasp  palms down: fist, open, pinch, open, repeated
 12 s  flip   palms down -> up -> down, slowly, 3 times

Usage (with .venv-vision):
    tools/record_ego_turns_v2.py [--name ego_turns3]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spoken_phases import run  # noqa: E402

PHASES = (("ready", 5.0, "get ready: BOTH hands, palms DOWN, fingers forward"),
          ("still", 4.0, "hold STILL"),
          ("bend", 10.0, "BEND: wrists UP and DOWN, slowly, 3 times"),
          ("turn", 10.0, "TURN: hands LEFT and RIGHT, slowly, 3 times"),
          ("grasp", 10.0, "GRASP, palms DOWN: fist, open, pinch, open ..."),
          ("flip", 12.0, "FLIP: palms DOWN - UP - DOWN, slowly, 3 times"))
SPEECH = {"ready": "준비. 양손 손바닥을 아래로, 손가락은 앞으로 해서 카메라에 보여 주세요.",
          "still": "그대로 멈춰 주세요.",
          "bend": "손바닥은 아래로 둔 채, 손목을 위아래로 천천히 꺾으세요. 세 번.",
          "turn": "손바닥은 아래로 둔 채, 손을 좌우로 천천히 돌리세요. 세 번.",
          "grasp": "손바닥은 아래로 둔 채, 주먹, 펴기, 엄지 검지 집기, 펴기를 반복하세요.",
          "flip": "손바닥을 위로 뒤집었다가 다시 아래로. 천천히 세 번."}

if __name__ == "__main__":
    run(PHASES, SPEECH, "ego_turns3", __doc__)
