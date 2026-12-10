#!/usr/bin/env python3
"""
demo_tracker_node_v5.py — demo_tracker_node_v3/v4.py plus a full-screen picture for an operator
who stands a few steps from the screen: the camera picture enlarged, thick hand skeletons, and
large text (what the arms are doing; whether each hand is seen).

With a hand camera that faces the operator (hand_yaw_deg over 90, vision/camera_roles.py) the
picture is mirrored, so the operator's left hand is on the left, as in a mirror.
Keys in the window: Esc or F leaves or enters full screen. Ctrl-C in the terminal stops as always.

Under each hand's status, one bar per finger (thumb, index, middle, ring, pinky): how open
the camera sees it. That is what the robot's fingers are being told.

Same topics and arguments as v3/v4, plus --sides position|tracked (v3's or v4's naming) and
--window X,Y,W,H (the window's place on the screen, e.g. the left half beside RViz; full screen
without it).

Usage (with .venv-vision; launch/teleop_real_v2.launch.py big:=true starts it):
    demo/demo_tracker_node_v5.py --source realsense --view ego --depth --fusion v3 --gpu --sides tracked
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import demo.demo_tracker_node as v1  # noqa: E402  (wraps HandTracker.detect, takes --banner)
from vision import camera_roles  # noqa: E402
from vision import hand_tracker_node_v5 as v5  # noqa: E402
from vision.hand_tracker_ego_v4 import TrackedDepthEgoHandTracker  # noqa: E402
from vision.rotation_hold import hold_rotation  # noqa: E402

WINDOW, SIZE = "teleop", (1440, 1080)
MIRROR = abs((float(camera_roles.cameras().get("hand_yaw_deg", 0.0)) + 180) % 360 - 180) > 90
FONT = cv2.FONT_HERSHEY_DUPLEX
HELP = ("MOVE YOUR HANDS: THE ARMS FOLLOW", "OPEN AND CLOSE: THE FINGERS FOLLOW", "ONE CAMERA. NO GLOVE. NO MARKER.")
PLACE = None                      # (x, y, w, h) of the window, or None for full screen
FINGERS = (("T", 4, 2, 1.2, 1.9), ("I", 8, 5, 0.9, 1.9), ("M", 12, 9, 0.9, 1.9), ("R", 16, 13, 0.9, 1.9), ("P", 20, 17, 0.9, 1.8))


def openness(world) -> list[float]:
    """0 (closed) to 1 (open) per FINGERS: fingertip-to-wrist over knuckle-to-wrist distance, rescaled."""
    out = []
    for _, tip, base, closed, opened in FINGERS:
        ratio = np.linalg.norm(world[tip] - world[0]) / max(np.linalg.norm(world[base] - world[0]), 1e-6)
        out.append(float(np.clip((ratio - closed) / (opened - closed), 0.0, 1.0)))
    return out


def big_picture(frame, hands, raw_hands, banner: str):
    """The operator's picture: `frame` enlarged to SIZE with the skeletons and the large text."""
    w, h = SIZE
    big = cv2.resize(frame, SIZE, interpolation=cv2.INTER_LINEAR)
    if MIRROR:
        big = cv2.flip(big, 1)
    for raw in raw_hands:
        pts = [(int((1 - x if MIRROR else x) * w), int(y * h)) for x, y, _ in raw.image_landmarks]
        for a, b in v1.BONES:
            cv2.line(big, pts[a], pts[b], v1.WHITE, 5, cv2.LINE_AA)
        for p in pts:
            cv2.circle(big, p, 8, v1.YELLOW, -1, cv2.LINE_AA)
    cv2.rectangle(big, (0, 0), (w, 110), (30, 30, 30), -1)
    cv2.putText(big, banner, (24, 78), FONT, 2.2, v1.RED if "MOVING" in banner or "REAL" in banner else v1.WHITE, 4, cv2.LINE_AA)
    cv2.rectangle(big, (0, h - 250), (w, h), (30, 30, 30), -1)
    for k, side in enumerate(v1.SIDES):                       # left hand on the left of the screen
        hand = hands.get(side)
        seen = hand is not None and hand.wrist is not None
        x0 = 24 + k * w // 2
        cv2.putText(big, f"{side.upper()}  {'OK' if seen else 'NOT SEEN'}", (x0, h - 170), FONT, 2.2,
                    v1.GREEN if seen else v1.RED, 5, cv2.LINE_AA)
        values = openness(hand.world_landmarks) if hand is not None else [0.0] * len(FINGERS)
        for j, ((name, *_), value) in enumerate(zip(FINGERS, values)):
            x = x0 + j * 135
            cv2.putText(big, name, (x, h - 50), FONT, 1.6, v1.WHITE, 3, cv2.LINE_AA)
            cv2.rectangle(big, (x + 45, h - 130), (x + 115, h - 40), (90, 90, 90), 2)
            if hand is not None:
                top = int(h - 40 - 90 * value)
                cv2.rectangle(big, (x + 45, top), (x + 115, h - 40), v1.GREEN if seen else v1.YELLOW, -1)
    if not any(h_ is not None for h_ in hands.values()):
        cv2.putText(big, "SHOW BOTH HANDS", (w // 2 - 420, h // 2), FONT, 3.0, v1.YELLOW, 6, cv2.LINE_AA)
    return big


class BigDemoTrackerNode(v1.DemoTrackerNode):
    """The big picture is drawn and shown in its own thread, from the newest frame only, so a slow
    screen never slows the tracking (b2, 2026-12-10: 14 fps with the drawing in the tracking loop)."""

    def __init__(self) -> None:
        super().__init__()
        self._newest, self._wake = None, threading.Event()
        threading.Thread(target=self._show, daemon=True).start()

    def publish(self, frame, hands, stamp) -> None:
        super().publish(frame, hands, stamp)
        self._newest = (frame.copy(), dict(hands), list(v1._last_raw))
        self._wake.set()

    def _show(self) -> None:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)      # no toolbar
        full = PLACE is None
        if full:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow(WINDOW, PLACE[2], PLACE[3])
            cv2.moveWindow(WINDOW, PLACE[0], PLACE[1])
        while True:
            self._wake.wait()
            self._wake.clear()
            time.sleep(0.04)                                  # at most ~15 pictures a second: the tracking comes first
            frame, hands, raw = self._newest
            picture = big_picture(frame, hands, raw, v1.BANNER)
            if PLACE is not None:                             # fill the window's shape: the picture, then what to do
                canvas = np.full((max(SIZE[0] * (PLACE[3] - 70) // PLACE[2], SIZE[1]), SIZE[0], 3), 30, np.uint8)
                canvas[:SIZE[1]] = picture
                for k, line in enumerate(HELP):
                    cv2.putText(canvas, line, (24, SIZE[1] + 90 + k * 90), FONT, 1.7, v1.WHITE, 3, cv2.LINE_AA)
                picture = canvas
            cv2.imshow(WINDOW, picture)
            if cv2.waitKey(1) & 0xFF in (27, ord("f"), ord("F")):
                full = not full
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)


if __name__ == "__main__":
    sides = "position"
    if "--sides" in sys.argv:
        i = sys.argv.index("--sides")
        sides = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    if "--window" in sys.argv:
        i = sys.argv.index("--window")
        PLACE = tuple(int(v) for v in sys.argv[i + 1].split(","))
        del sys.argv[i:i + 2]
    v5.DepthHandTrackerNode = BigDemoTrackerNode
    if sides == "tracked":
        v5.DepthEgoHandTracker = TrackedDepthEgoHandTracker
    plain = v5.fusion_factory
    v5.fusion_factory = lambda name: hold_rotation(plain(name))
    v5.main()
