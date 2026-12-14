#!/usr/bin/env python3
"""
retarget_node_ego_v3.py — hand/retarget_node_ego_v2.py with URDF-aligned left-hand limits.

Why this exists:
  `allegro_vision_teleop/safety_utils.py` still carries inverted left-hand abduction limits
  (`joint10: (-1.309, +0.384)`, `joint30: (-0.384, +1.309)`, `joint40: (-0.436, +1.309)`),
  whereas `urdf/allegro_hand_v6_left.urdf` (used by DexPilot's RobotWrapper) carries the
  hardware-verified limits (`joint10: (-0.384, +1.309)`, `joint30: (-1.309, +0.384)`,
  `joint40: (-1.309, +0.436)`).

  In v2, both `PinchRetargeter` (line 38) and `retargeting_node_v3.py` (line 213) clipped the
  left hand against `safety_utils.get_joint_limits("left")`. This v3 patches
  `safety_utils.JOINT_LIMITS_LEFT` in-process from `urdf/allegro_hand_v6_left.urdf` without
  modifying `~/allegro_vision_teleop`, and preserves v2's thumb/index pad-distance refinement.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
HAND_REPO = Path(os.environ.get("ALLEGRO_TELEOP_DIR", Path.home() / "allegro_vision_teleop"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HAND_REPO))

from hand.hand_bridge_node_v2 import CONTROLLER_JOINT_ORDER, load_urdf_joint_limits  # noqa: E402
import safety_utils as su_mod  # noqa: E402


def patch_left_limits_from_urdf(hand_repo: Path = HAND_REPO) -> None:
    """Align safety_utils.JOINT_LIMITS_LEFT (and union JOINT_LIMITS) with the verified left URDF."""
    lo, hi = load_urdf_joint_limits(hand_repo, "left")
    for idx, name in enumerate(CONTROLLER_JOINT_ORDER):
        lim = (float(lo[idx]), float(hi[idx]))
        su_mod.JOINT_LIMITS_LEFT[name] = lim
        su_mod.JOINT_LIMITS_LEFT[f"ah_{name}"] = lim
        r_lo, r_hi = su_mod.JOINT_LIMITS_RIGHT[name]
        union = (min(lim[0], r_lo), max(lim[1], r_hi))
        su_mod.JOINT_LIMITS[name] = union
        su_mod.JOINT_LIMITS[f"ah_{name}"] = union


patch_left_limits_from_urdf()

from hand.retarget_node_ego_v2 import PinchRetargeter, node  # noqa: E402


if __name__ == "__main__":
    node.VisionDexPilotRetargeter = PinchRetargeter
    node.main()
