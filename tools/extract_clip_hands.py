#!/usr/bin/env python3
"""
extract_clip_hands.py — the two hands' MediaPipe world landmarks per frame of a colour clip
(tools/record_fixed_grasp.py), named as the ego tracker names them. For tools/eval_retarget_clip.py.

Usage (with .venv-vision):
    tools/extract_clip_hands.py data/clips/fixed_grasp        # -> data/results/hands_fixed_grasp.npz
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from vision.camera import CameraCalibration  # noqa: E402
from vision.hand_tracker_ego import EgoHandTracker  # noqa: E402


def main() -> None:
    clip = Path(sys.argv[1])
    meta = json.loads((clip / "meta.json").read_text())
    c = meta["color"]
    K = np.array([[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]])
    tracker = EgoHandTracker(CameraCalibration((c["width"], c["height"]), K, np.zeros(5)), gpu=True)
    video = cv2.VideoCapture(str(clip / "color.avi"))
    n = len(meta["frames"])
    world = {s: np.full((n, 21, 3), np.nan) for s in ("left", "right")}
    for i, frame in enumerate(meta["frames"]):
        ok, image = video.read()
        if not ok:
            break
        for side, hand in tracker.process(image, frame["t"]).items():
            world[side][i] = hand.world_landmarks
    out = REPO / "data" / "results" / f"hands_{clip.name}.npz"
    np.savez(out, t=[f["t"] for f in meta["frames"]], phase=[f["phase"] for f in meta["frames"]],
             left=world["left"], right=world["right"])
    print(f"{n} frames; seen left {int(np.isfinite(world['left'][:, 0, 0]).sum())}, "
          f"right {int(np.isfinite(world['right'][:, 0, 0]).sum())} -> {out}")


if __name__ == "__main__":
    main()
