#!/usr/bin/env python3
"""
eval_left_right.py — the position rule against label + tracking, on one clip's raw hands.

Input: data/results/raw_hands_<clip>.npz (tools/extract_raw_hands.py). Rules:
  position  vision/handedness_ego.EgoSides (what the ego tracker uses)
  label     each frame's own label (two with the same label: the higher score keeps it)
  tracked   vision/handedness_track.TrackedSides
Per phase and rule: how often each side is published, how often a side's hand carries the
other label (over a phase this should be near the label's own error rate, a few percent;
near 100 % means the names are the wrong way round), and jumps: frames where a side's
palm moves more than 0.15 of the picture's width since the frame before.

Usage (with .venv-vision):
    tools/eval_left_right.py ego_cross [--sheet out.jpg --phase cross]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from vision.handedness import Detection  # noqa: E402
from vision.handedness_ego import EgoSides  # noqa: E402
from vision.handedness_track import Hand, TrackedSides, other, palm_xy  # noqa: E402


def by_label(hands, t):
    if len(hands) == 1:
        return {hands[0].side: 0}
    if len(hands) == 2:
        if hands[0].side != hands[1].side:
            return {hands[0].side: 0, hands[1].side: 1}
        i = int(np.argmax([h.score for h in hands]))
        return {hands[i].side: i, other(hands[i].side): 1 - i}
    return {}


def run(d) -> dict[str, np.ndarray]:
    ego, tracked = EgoSides(), TrackedSides()
    rules = {"position": lambda h, t: ego([Detection(x.side, x.score, x.xy[0]) for x in h], t), "label": by_label, "tracked": tracked}
    n = len(d["t"])
    out = {r: np.full((n, 2), -1) for r in rules}           # [frame, (left, right)] -> index of the hand, or -1
    for i in range(n):
        hands = [Hand(str(d["side"][i, k]), float(d["score"][i, k]), palm_xy(d["image"][i, k])) for k in range(int(d["n"][i]))]
        for r, rule in rules.items():
            for s, k in rule(hands, float(d["t"][i])).items():
                out[r][i, 0 if s == "left" else 1] = k
    out["swaps"] = tracked.swaps
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clip")
    p.add_argument("--sheet", type=Path, help="write a contact sheet of --phase with the tracked names")
    p.add_argument("--phase", default="cross")
    args = p.parse_args()
    d = np.load(REPO / "data" / "results" / f"raw_hands_{args.clip}.npz")
    out = run(d)
    palm = np.array([[palm_xy(d["image"][i, k]) if k < d["n"][i] else (np.nan, np.nan) for k in range(2)] for i in range(len(d["t"]))])
    print(f"{args.clip}: tracked rule swapped names {out['swaps']} time(s)")
    for ph in dict.fromkeys(d["phase"]):
        keep = d["phase"] == ph
        print(f"== {ph} ({int(keep.sum())} frames; hands 0/1/2: " + "/".join(str(int((d['n'][keep] == k).sum())) for k in (0, 1, 2)) + ")")
        for r in ("position", "label", "tracked"):
            line = f"   {r:8s}"
            for c, s in enumerate(("left", "right")):
                idx = np.where(keep & (out[r][:, c] >= 0))[0]
                k = out[r][idx, c]
                wrong = float(np.mean(d["side"][idx, k] != s)) if len(idx) else float("nan")
                xy = palm[idx, k]
                consecutive = np.diff(idx) == 1
                jumps = int((np.linalg.norm(np.diff(xy, axis=0), axis=1)[consecutive] > 0.15).sum()) if len(idx) > 1 else 0
                line += f" | {s}: {len(idx):3d} frames, other label {100 * wrong:3.0f}%, jumps {jumps:2d}"
            print(line)
    if args.sheet:
        import cv2
        idx = np.where(d["phase"] == args.phase)[0]
        want = idx[np.linspace(0, len(idx) - 1, 24).astype(int)]
        cap, frames, i = cv2.VideoCapture(str(REPO / "data" / "clips" / args.clip / "color.avi")), [], 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i in want:
                for c, (s, col) in enumerate((("left", (0, 255, 0)), ("right", (0, 128, 255)))):
                    k = out["tracked"][i, c]
                    if k >= 0:
                        pts = (d["image"][i, k][:, :2] * (f.shape[1], f.shape[0])).astype(int)
                        for q in pts:
                            cv2.circle(f, tuple(q), 3, col, -1)
                        cv2.putText(f, s[0].upper(), tuple(pts[0] + [0, 34]), cv2.FONT_HERSHEY_SIMPLEX, 1.3, col, 3)
                cv2.putText(f, f"{args.phase} #{i}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                frames.append(cv2.resize(f, (320, 240)))
            i += 1
        cv2.imwrite(str(args.sheet), np.vstack([np.hstack(frames[r:r + 6]) for r in range(0, 24, 6)]))


if __name__ == "__main__":
    main()
