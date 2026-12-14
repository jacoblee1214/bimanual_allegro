"""Operator-approved handover of this workstation's dedicated manual hand bringups."""
import os
import re
import subprocess
from pathlib import Path

from home_graph import require_home_graph
from robot_connections import require_free_arms

# Match the set hand.sh down would select. Refuse if any match is outside the dedicated sessions.
LAUNCH = re.compile(r"^[^ ]*python3[^ ]* [^ ]*/ros2 launch .*(allegro_hand_bringup|allegro_hand\.launch\.py|bimanual_hand_bringup_v4)")


def sessions(repo):
    known = set()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv = os.fsdecode((proc / "cmdline").read_bytes()).rstrip("\0").split("\0")
            if not LAUNCH.match(" ".join(argv)):
                continue
            pid = int(proc.name)
            env = (proc / "environ").read_bytes().split(b"\0")
            if (proc.stat().st_uid != os.getuid() or os.getsid(pid) != pid
                    or argv[3:4] != [str(repo / "launch/allegro_hand_bringup.launch.py")]
                    or b"ROS_DOMAIN_ID=42" not in env or "hardware:=hardware" not in argv
                    or not any(f"namespace:={side}" in argv and f"hand:={side}" in argv for side in ("left", "right"))):
                raise SystemExit("별도 손 실행이 있어 자동 전환할 수 없습니다. 장비 운영자에게 확인하세요.")
            known.add(pid)
        except (FileNotFoundError, ProcessLookupError):
            continue
    if not known:
        raise SystemExit("인계할 로컬 손 단독 실행을 확인할 수 없습니다.")
    return known


def main():
    repo = Path(os.environ.get("ALLEGRO_TELEOP_DIR", Path.home() / "allegro_vision_teleop")).resolve()
    require_free_arms()
    require_home_graph()
    before = sessions(repo)
    print("손 드라이버 종료 시 물체를 놓을 수 있습니다. 기존 작업 종료와 빈손 상태를 확인하세요.", flush=True)
    if input("Type 'release hands' to stop the manual hand drivers: ").strip() != "release hands":
        raise SystemExit("전환 취소")
    require_home_graph()
    require_free_arms()
    if before != sessions(repo):
        raise SystemExit("승인 중 손 실행이 바뀌어 취소했습니다.")
    subprocess.run([str(repo / "hand_ctl/hand.sh"), "down"], check=True)


if __name__ == "__main__":
    main()
