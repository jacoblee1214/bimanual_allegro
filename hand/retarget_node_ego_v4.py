#!/usr/bin/env python3
"""
retarget_node_ego_v4.py — hand/retarget_node_ego_v3.py upgraded for arm-motion-invariant hand retargeting.

Why bimanual arm-follow retargeting felt worse than standalone hand-only retargeting:
  In standalone hand-only teleop, the operator's hand stays at a steady distance from the camera
  and MediaPipe's predicted hand length stays constant (~0.25 m). During bimanual arm-follow
  (measured on show_follow_real_20261210_163632_302403), moving the arms caused MediaPipe's 3D
  world-landmark hand length to shrink/grow between 0.186 m and 0.267 m, and caused 15% of left-hand
  frames to invert depth chirality (chirality_score > 0). Under a fixed scaling=1.65, a shrunk hand
  made DexPilot curl open fingers by ~70 deg.

What v4 adds (preserving v1/v2/v3 untouched):
  1. Per-frame hand-length normalization in canonical space (`normalize_canonical`): normalizes each
     frame's canonical keypoints to the nominal operator hand length (`robot_length / scaling`,
     clamped to [0.75, 1.45]x) so moving the arms closer/farther from the camera never makes open
     fingers falsely curl or closed fists stop short.
  2. Ego chirality guard: reflects canonical Y when MediaPipe clearly inverts depth chirality
     (`score > +0.004` on left, `score < -0.015` on right).
  3. Retains v3's hardware-verified left URDF limits, v2's left thumb/index pinch refinement, and
     v1's `-70 deg` thumb palm-side seed guard.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

REPO = Path(__file__).resolve().parents[1]
HAND_REPO = Path(os.environ.get("ALLEGRO_TELEOP_DIR", Path.home() / "allegro_vision_teleop"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HAND_REPO))

from dexpilot_retarget import chirality_score  # noqa: E402
from retarget.model import hand_length  # noqa: E402
from hand.retarget_node_ego_v3 import PinchRetargeter, node, patch_left_limits_from_urdf  # noqa: E402

patch_left_limits_from_urdf()


def normalize_canonical(
    canonical: np.ndarray,
    side: str,
    robot_length: float,
    nominal_scale: float = 1.65,
) -> np.ndarray:
    """Make canonical hand keypoints invariant to MediaPipe arm-motion scale drift and depth flips."""
    cc = np.asarray(canonical, dtype=np.float64).reshape(21, 3).copy()
    sc = chirality_score(cc)
    if (side == "left" and sc > 0.004) or (side == "right" and sc < -0.015):
        cc[:, 1] *= -1.0
    hl = hand_length(cc)
    if 0.08 < hl < 0.45 and robot_length > 0.0 and nominal_scale > 0.0:
        target_hl = robot_length / nominal_scale
        ratio = float(np.clip(target_hl / hl, 0.75, 1.45))
        cc *= ratio
    return cc


class ArmInvariantPinchRetargeter(PinchRetargeter):
    def to_canonical(self, landmarks: Iterable[float] | np.ndarray, metric: bool = True) -> np.ndarray:
        c = super().to_canonical(landmarks, metric=metric)
        if not metric:
            return c
        return normalize_canonical(
            c,
            side=self.hand_side,
            robot_length=float(self.model.spec.robot_length),
            nominal_scale=float(self.scaling_factor),
        )


if __name__ == "__main__":
    node.VisionDexPilotRetargeter = ArmInvariantPinchRetargeter
    node.main()
