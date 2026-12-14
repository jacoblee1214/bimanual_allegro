#!/usr/bin/env python3
"""Return both arms to a chosen show config's initial pose (show_follow.yaml or show_audience.yaml).

Extends tools/return_show_home_v2.py (v1 and v2 are kept untouched) so the operator can return to
either the normal forward HOME (`config/show_follow.yaml`) or the audience-facing palm-forward
initial pose (`config/show_audience.yaml`), matching whichever mode is selected in the panel.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO


def target_home_deg(config_path: Path) -> dict[str, np.ndarray]:
    data = yaml.safe_load(config_path.read_text())["home_q"]
    return {side: np.degrees(np.asarray(data[side], dtype=float)) for side in ("left", "right")}


def main() -> None:
    sys.path.insert(0, str(REPO / "tools"))
    from home_graph import require_home_graph  # noqa: E402
    from robot_connections import require_free_arms  # noqa: E402
    from stage_audience_v2 import close_to, read_joints  # noqa: E402
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "config/show_follow.yaml")
    p.add_argument("--label", default="", help="Human-readable pose name for prompts")
    p.add_argument("--speed", type=float, default=5.0, help="deg/s (default 5)")
    args = p.parse_args()

    cfg_path = args.config if args.config.is_absolute() else (ROOT / args.config)
    label = args.label or ("관객 초기 자세" if "audience" in cfg_path.name else "HOME")

    require_home_graph()
    require_free_arms()
    arms = yaml.safe_load((ROOT / "config/robots.local.yaml").read_text())["xarm"]
    targets = target_home_deg(cfg_path)
    moves = []
    for side in ("left", "right"):
        current = read_joints(arms[side])
        target = targets[side]
        if close_to(current, target):
            continue
        if np.max(np.abs(current - target)) > 90:
            raise SystemExit(f"{side}: {label}까지 90도를 넘는 관절이 있어 현장 자세 확인이 필요합니다.")
        print(f"{side} · 현재 {current.round(1)} → {label} {target.round(1)}", flush=True)
        moves.append((side, current, target))
    if moves and input(f"Type 'home' to move the arms to {label}: ").strip() != "home":
        raise SystemExit("복귀 취소")
    for side, current, target in moves:
        require_home_graph()
        require_free_arms()
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/move_joints.py"),
                "--side",
                side,
                "--expect",
                *map(str, current),
                "--target",
                *map(str, target),
                "--speed",
                str(args.speed),
                "--enable",
            ],
            check=True,
        )
        if not close_to(read_joints(arms[side]), target):
            raise SystemExit(f"{side}: {label} 도착 확인 실패")
    print(f"양팔 {label} 도착 확인", flush=True)


if __name__ == "__main__":
    main()
