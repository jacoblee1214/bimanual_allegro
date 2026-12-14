"""Return the arms to the normal show's HOME, with measured starts and arrival checks."""
import subprocess
import sys

import numpy as np
import yaml

from home_graph import require_home_graph
from stage_audience import ROOT, close_to, read_joints, require_free_arms


def main():
    require_home_graph()
    require_free_arms()
    cfg = ROOT / "config"
    arms = yaml.safe_load((cfg / "robots.local.yaml").read_text())["xarm"]
    home = yaml.safe_load((cfg / "show_follow.yaml").read_text())["home_q"]
    moves = []
    for side in ("left", "right"):
        current = read_joints(arms[side])
        target = np.degrees(home[side])
        if close_to(current, target):
            continue
        if np.max(np.abs(current - target)) > 90:
            raise SystemExit(f"{side}: HOME까지 90도를 넘는 관절이 있어 현장 자세 확인이 필요합니다.")
        print(f"{side} · 현재 {current.round(1)} → HOME {target.round(1)}", flush=True)
        moves.append((side, current, target))
    if moves and input("Type 'home' to return the arms to HOME: ").strip() != "home":
        raise SystemExit("복귀 취소")
    for side, current, target in moves:
        require_home_graph()
        require_free_arms()
        subprocess.run([sys.executable, str(ROOT / "tools/move_joints.py"), "--side", side,
                        "--expect", *map(str, current), "--target", *map(str, target),
                        "--speed", "5", "--enable"], check=True)
        if not close_to(read_joints(arms[side]), target):
            raise SystemExit(f"{side}: HOME 도착 확인 실패")
    print("양팔 HOME 도착 확인", flush=True)


if __name__ == "__main__":
    main()
