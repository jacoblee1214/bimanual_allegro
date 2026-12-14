#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
source "$HOME/v6f_manuse_teleoperation/install/setup.bash"
if [[ -f "$HOME/xarm_ws/install/setup.bash" ]]; then source "$HOME/xarm_ws/install/setup.bash"; fi
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
if [[ $# == 0 || ( $# == 1 && ( $1 == --prepare-real || $1 == --prepare-home || $1 == --real-panel ) ) ]]; then exec /usr/bin/python3 show/demo_panel_v4.py "$@"; fi
[[ $# == 2 ]] || exit 2
profile=$1
mode=$2
case "$profile" in
  home) [[ $mode == real ]] || exit 2; cfg=config/show_follow_v2.yaml;;
  home_audience) [[ $mode == real ]] || exit 2; cfg=config/show_audience_v2.yaml;;
  audience|follow|wrist) cfg=config/show_${profile}_v2.yaml;;
  *) exit 2;;
esac
case "$mode" in replay|sim) export ROS_DOMAIN_ID=77;; real) export ROS_DOMAIN_ID=42;; *) exit 2;; esac
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/bimanual-demo-$UID.lock"
flock -n 9 || { echo "Another demo is running."; exit 1; }
tag="show_${profile}_${mode}_$(date +%Y%m%d_%H%M%S)_$$"
if [[ $profile == home ]]; then
    exec .venv-arm/bin/python tools/return_show_home_v3.py --config config/show_follow_v2.yaml --label "일반 HOME"
fi
if [[ $profile == home_audience ]]; then
    exec .venv-arm/bin/python tools/return_show_home_v3.py --config config/show_audience_v2.yaml --label "관객 초기 자세"
fi
# Reject existing robot pipelines sharing our command topics before starting another one.
nodes="$(ros2 node list --no-daemon --spin-time 2)"
if grep -Eq '^/(left|right)/' <<<"$nodes"; then
    if [[ $mode != real ]]; then echo "다른 가상 로봇 실행이 도메인 $ROS_DOMAIN_ID 에 있습니다."; exit 1; fi
    /usr/bin/python3 tools/handoff_show_hands.py
    sleep 0.8
    nodes="$(ros2 node list --no-daemon --spin-time 2)"
    if grep -Eq '^/(left|right)/' <<<"$nodes"; then echo "아직 다른 팔 또는 손 노드가 있습니다."; exit 1; fi
fi
if [[ $mode == replay ]]; then
    tools/run_clip_sim_v2.sh "$tag" data/clips/ego_turns2 --config "$cfg" --duration 55
    for side in left right; do
        for topic in wrist hand_cmd hand_meas; do
            grep -q "^${side}_${topic}," "data/runs/$tag/record.csv" || {
                echo "Replay missing ${side}_${topic}. See data/runs/$tag/launch.log"; exit 1;
            }
        done
    done
    if grep -Eq 'Traceback|process has died' "data/runs/$tag/launch.log"; then
        echo "Replay node exited with an error. See data/runs/$tag/launch.log"; exit 1
    fi
    exit 0
fi
arms=sim
hands=mock
launcher=tools/run_teleop_real_v6.sh
if [[ $mode == real ]]; then
    hand_repo="${ALLEGRO_TELEOP_DIR:-$HOME/allegro_vision_teleop}"
    .venv-vision/bin/python - <<'CAMERA'
import pyrealsense2 as rs
from vision.camera_roles import cameras
roles = cameras()
selected = [dev for dev in rs.context().query_devices()
            if dev.get_info(rs.camera_info.serial_number) == str(roles.get("hand"))]
if len(selected) != 1 or "D456" not in selected[0].get_info(rs.camera_info.name) or roles.get("stage"):
    raise SystemExit("복도 손 카메라(D456) 단독 설정을 확인하세요: config/cameras.local.yaml")
print("손 입력: 복도 RealSense D456", flush=True)
CAMERA
    /usr/bin/python3 tools/robot_connections.py
    "$launcher" --preflight --config "$cfg" --hands both
    if [[ $profile == audience ]]; then
        .venv-arm/bin/python tools/stage_audience_v2.py
    else
        arms=real
    fi
    hands=both
fi
exec "$launcher" "$tag" --arms "$arms" --hands "$hands" --config "$cfg" --duration 0 --sides tracked --no-rviz
