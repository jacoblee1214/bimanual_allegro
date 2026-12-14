#!/usr/bin/env python3
"""
hand_video_at.py — the hand camera's pictures at given record.csv times, side by side in one image.

Usage (with .venv-vision):
    tools/hand_video_at.py data/runs/<tag> 12.5 30 41.2      # -> data/runs/<tag>/hand_at.jpg
"""
import re
import sys
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    run, times = Path(sys.argv[1]), [float(v) for v in sys.argv[2:]]
    t0 = float(re.search(r"t0_monotonic ([0-9.]+)", (run / "record.log").read_text()).group(1))
    frames = np.loadtxt(run / "hand_frames.csv", delimiter=",", skiprows=1, ndmin=2)
    video = cv2.VideoCapture(str(run / "hand.mp4"))
    tiles = []
    for t in times:
        n = int(frames[np.argmin(np.abs(frames[:, 1] - (t0 + t))), 0])
        video.set(cv2.CAP_PROP_POS_FRAMES, n)
        ok, image = video.read()
        if not ok:
            continue
        cv2.putText(image, f"t={t:.1f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        tiles.append(image)
    out = run / "hand_at.jpg"
    cv2.imwrite(str(out), np.hstack(tiles))
    print(out)


if __name__ == "__main__":
    main()
