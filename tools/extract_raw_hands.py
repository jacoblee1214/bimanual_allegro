#!/usr/bin/env python3
"""
extract_raw_hands.py — every hand the detector finds in a clip, before any left/right rule.

tools/extract_ego_detections.py stores the hands after vision/handedness_ego.py has named
them. For comparing left/right rules (docs/14_left_right.md) this keeps what the detector
gave: up to two hands per frame in the detector's order, each with MediaPipe's own label.

Writes data/results/raw_hands_<clip>.npz:
  t (N,), phase (N,) str
  n (N,)                     hands found in the frame (0..2)
  image (N, 2, 21, 3)        image landmarks (x, y over width, height), NaN if absent
  world (N, 2, 21, 3)        world landmarks, metres
  side (N, 2) str            the label as a side: "left", "right" or ""
  score (N, 2)               the label's score

Usage (with .venv-vision):
    tools/extract_raw_hands.py data/clips/ego_cross
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from vision.hand_tracker import HandTracker  # noqa: E402


def main() -> None:
    clip = Path(sys.argv[1])
    rows = [json.loads(line) for line in open(clip / "frames.jsonl")]
    tracker = HandTracker(gpu=True)
    to_side = tracker.label_to_side
    cap = cv2.VideoCapture(str(clip / "color.avi"))
    n = len(rows)
    out = {"t": np.array([r["t"] for r in rows]), "phase": np.array([r["phase"] for r in rows]),
           "n": np.zeros(n, int), "image": np.full((n, 2, 21, 3), np.nan), "world": np.full((n, 2, 21, 3), np.nan),
           "side": np.full((n, 2), "", dtype="<U5"), "score": np.full((n, 2), np.nan)}
    for i, row in enumerate(rows):
        ok, frame = cap.read()
        if not ok:
            break
        hands = tracker.detect(frame, row["t"])[:2]
        out["n"][i] = len(hands)
        for k, h in enumerate(hands):
            out["image"][i, k], out["world"][i, k] = h.image_landmarks, h.world_landmarks
            out["side"][i, k], out["score"][i, k] = to_side.get(h.label, ""), h.score
    path = REPO / "data" / "results" / f"raw_hands_{clip.name}.npz"
    np.savez_compressed(path, **out)
    print(f"{n} frames; hands per frame: " + ", ".join(f"{k}: {int((out['n'] == k).sum())}" for k in (0, 1, 2)) + f" -> {path}")


if __name__ == "__main__":
    main()
