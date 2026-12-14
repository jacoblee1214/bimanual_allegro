#!/usr/bin/env python3
"""
compare_retarget_nodes.py — the hand retargeting nodes side by side, on what real runs recorded.

A run's record.csv holds the landmarks the retargeting got (record_run_v3.py). This solves them
again, in order, with one of this repo's retargeting nodes, and scores each finger as
tools/eval_retarget_run.py does: correlation between how open the human finger is and how bent
the robot finger is told to be (strongly negative = follows), and the bend when open and closed.
Only the solver is compared: the nodes' input median/EMA and the hand bridge are left out, the
same for every node. The warm start is dropped after 0.3 s without the hand, as the node does.

Each node patches the hand repo's classes when imported, so one node per process:

    ~/allegro_vision_teleop/.venv-retarget/bin/python tools/compare_retarget_nodes.py ego    data/runs/<run> ...
    ~/allegro_vision_teleop/.venv-retarget/bin/python tools/compare_retarget_nodes.py ego_v4 data/runs/<run> ...

node: ego (hand/retarget_node_ego.py), ego_v2, ego_v3, ego_v4.
"""
import csv
import importlib
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

FINGERS = (("thumb", 4, 2, (2, 3)), ("index", 8, 5, (5, 6, 7)), ("middle", 12, 9, (9, 10, 11)),
           ("ring", 16, 13, (13, 14, 15)), ("little", 20, 17, (17, 18, 19)))
GAP = 0.3


def retargeter_class(name: str):
    module = importlib.import_module(f"hand.retarget_node_{name}")
    if name == "ego":
        return module.node.VisionDexPilotRetargeter            # patched in place by guarded()
    if name == "ego_v4":
        return module.ArmInvariantPinchRetargeter
    return module.PinchRetargeter


def landmarks(run: Path, side: str):
    rows = []
    with open(run / "record.csv") as f:
        for r in csv.reader(f):
            if r and r[0] == f"{side}_landmarks":
                rows.append([float(v) for v in r[1:]])
    a = np.array(rows)
    return (a[:, 0], a[:, 1:].reshape(-1, 21, 3)) if len(a) else (None, None)


def score(world: np.ndarray, q: np.ndarray) -> list[str]:
    out = []
    for name, tip, knuckle, joints in FINGERS:
        human = np.linalg.norm(world[:, tip] - world[:, 0], axis=1) / np.linalg.norm(world[:, knuckle] - world[:, 0], axis=1)
        robot = np.degrees(q[:, joints].sum(axis=1))
        lo, hi = np.percentile(human, [10, 90])
        out.append(f"{name[:3]} {robot[human >= hi].mean():4.0f}/{robot[human <= lo].mean():4.0f} ({np.corrcoef(human, robot)[0, 1]:+.2f})")
    return out


def main() -> None:
    name, runs = sys.argv[1], [Path(p) for p in sys.argv[2:]]
    cls = retargeter_class(name)
    for run in runs:
        for side in ("left", "right"):
            t, world = landmarks(run, side)
            if world is None or len(world) < 100:
                continue
            r = cls(hand_side=side, undo_mirror=False, scaling=1.65)
            q, last = [], -1e9
            for ti, w in zip(t, world):
                if ti - last > GAP:
                    r.reset()
                last = ti
                q.append(r(w.reshape(-1), metric=True))
            q = np.array(q)
            print(f"{name:7s} {run.name[:28]:28s} {side:5s} {len(q):5d} | " + "  ".join(score(world, q)), flush=True)


if __name__ == "__main__":
    main()
