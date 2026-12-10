#!/usr/bin/env python3
"""
demo_tracker_node_v5.py — demo_tracker_node_v3/v4.py plus a full-screen picture for an operator
who stands a few steps from the screen: the camera picture enlarged, thick hand skeletons, and
large text (what the arms are doing; whether each hand is seen).

With a hand camera that faces the operator (hand_yaw_deg over 90, vision/camera_roles.py) the
picture is mirrored, so the operator's left hand is on the left, as in a mirror.
Keys in the window: Esc or F leaves or enters full screen. Ctrl-C in the terminal stops as always.

Same topics and arguments as v3/v4, plus --sides position|tracked (v3's or v4's naming).

Usage (with .venv-vision; launch/teleop_real_v2.launch.py big:=true starts it):
    demo/demo_tracker_node_v5.py --source realsense --view ego --depth --fusion v3 --gpu --sides tracked
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import demo.demo_tracker_node as v1  # noqa: E402  (wraps HandTracker.detect, takes --banner)
from vision import camera_roles  # noqa: E402
from vision import hand_tracker_node_v5 as v5  # noqa: E402
from vision.hand_tracker_ego_v4 import TrackedDepthEgoHandTracker  # noqa: E402
from vision.rotation_hold import hold_rotation  # noqa: E402

WINDOW, SIZE = "teleop", (1440, 1080)
MIRROR = abs((float(camera_roles.cameras().get("hand_yaw_deg", 0.0)) + 180) % 360 - 180) > 90
FONT = cv2.FONT_HERSHEY_DUPLEX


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
    cv2.rectangle(big, (0, h - 130), (w, h), (30, 30, 30), -1)
    for k, side in enumerate(v1.SIDES):                       # left hand on the left of the screen
        hand = hands.get(side)
        seen = hand is not None and hand.wrist is not None
        text = f"{side.upper()}  {'OK' if seen else 'NOT SEEN'}"
        cv2.putText(big, text, (24 + k * w // 2, h - 40), FONT, 2.4, v1.GREEN if seen else v1.RED, 5, cv2.LINE_AA)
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
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        full = True
        while True:
            self._wake.wait()
            self._wake.clear()
            frame, hands, raw = self._newest
            cv2.imshow(WINDOW, big_picture(frame, hands, raw, v1.BANNER))
            if cv2.waitKey(1) & 0xFF in (27, ord("f"), ord("F")):
                full = not full
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)


if __name__ == "__main__":
    sides = "position"
    if "--sides" in sys.argv:
        i = sys.argv.index("--sides")
        sides = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    v5.DepthHandTrackerNode = BigDemoTrackerNode
    if sides == "tracked":
        v5.DepthEgoHandTracker = TrackedDepthEgoHandTracker
    plain = v5.fusion_factory
    v5.fusion_factory = lambda name: hold_rotation(plain(name))
    v5.main()
