#!/usr/bin/env bash
# run_clip_sim.sh — the whole teleop in simulation, fed by a recorded clip instead of the camera.
# No camera, no robot: for trying a config (wrist rotation, limits) on motion that is already recorded.
#
#   tools/run_clip_sim.sh <tag> <clip dir> [--config FILE] [--pitch DEG] [--duration S] [--sides position|tracked]
#
# --pitch: the camera's tilt when the clip was recorded (the clip's own R_CB if left out).
# Logs: data/runs/<tag>/ (launch.log, record.csv); prints tools/analyze_run.py and analyze_wrist_rotation.py.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
[ $# -ge 2 ] || { sed -n '2,8p' "$0"; exit 1; }
TAG="$1" CLIP="$2"; shift 2
CONFIG=config/teleop_center_rot.yaml PITCH= DURATION=55 SIDES=tracked
while [ $# -gt 0 ]; do
  case "$1" in
    --config) CONFIG="$2"; shift ;;
    --pitch) PITCH="$2"; shift ;;
    --duration) DURATION="$2"; shift ;;
    --sides) SIDES="$2"; shift ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
  shift
done
set +u
source /opt/ros/jazzy/setup.bash
source "$HOME/v6f_manuse_teleoperation/install/setup.bash"
[ -f "$HOME/xarm_ws/install/setup.bash" ] && source "$HOME/xarm_ws/install/setup.bash"
set -u
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-77}" RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
ARM_PY="$REPO/.venv-arm/bin/python" VISION_PY="$REPO/.venv-vision/bin/python"
LOG="$REPO/data/runs/$TAG"
[ ! -e "$LOG" ] || { echo "[!] $LOG exists; pick another tag"; exit 1; }
mkdir -p "$LOG"
"$VISION_PY" - "$CLIP" "$LOG/ego_camera.yaml" "$PITCH" <<'PY'
import json, sys
from pathlib import Path
import numpy as np, yaml
sys.path.insert(0, "tools")
from measure_camera_tilt import mapping_from_up
clip, out, pitch = sys.argv[1:4]
R = json.loads((Path(clip) / "meta.json").read_text())["R_CB"]
if pitch:
    a = np.radians(float(pitch))
    R = mapping_from_up(np.array([0.0, -np.cos(a), -np.sin(a)])).tolist()
Path(out).write_text(yaml.safe_dump({"R_CB": R}))
PY
"$ARM_PY" tools/record_run_v3.py > "$LOG/record.csv" 2> "$LOG/record.log" & REC=$!
trap 'kill -TERM $REC 2>/dev/null || true' EXIT
ros2 launch launch/teleop_real_v2.launch.py arms:=sim hands:=mock rviz:=false source:="clip:$CLIP" config:="$CONFIG" \
  sides:="$SIDES" camera:="$LOG/ego_camera.yaml" duration:="$DURATION" > "$LOG/launch.log" 2>&1 || true
kill -TERM $REC 2>/dev/null || true
wait $REC 2>/dev/null || true
"$ARM_PY" tools/analyze_run.py "$LOG/record.csv" || true
echo "== wrist orientation"
"$ARM_PY" tools/analyze_wrist_rotation.py "$LOG/record.csv" || true
grep -hE "Traceback|Error|outside" "$LOG/launch.log" | tail -n 5 || true
