#!/usr/bin/env bash
# run_teleop_real_v6.sh — Staged real-hardware launcher extending run_teleop_real_v2.sh
# (docs/16_real_teleop_transition.md). Calls the same launch/teleop_real_v4.launch.py.
#
# Additions over v2 (v2 is kept untouched):
#   1. --preflight               Read-only hardware & config check (tools/preflight_real_v2.py); moves nothing.
#   2. --stage 1|2|3|4|5         Safe step-by-step real-hardware presets (overridable by explicit flags):
#        1 : arms=dry,  hands=mock, config=teleop_same_15cm.yaml      (zero motion rehearsal)
#        2 : arms=dry,  hands=both, config=teleop_same_15cm.yaml      (real hands only)
#        3 : arms=real, hands=both, config=teleop_same_15cm.yaml      (real 1:1 15 cm pos + real hands, 0.3 rad/s)
#        4 : arms=real, hands=both, config=teleop_center_rot_v2.yaml  (inward + wrist rot <=45 deg, all joints 0.3 rad/s)
#        5 : arms=real, hands=both, config=teleop_center_rot_v3.yaml  (inward + wrist rot <=45 deg, wrist 5-7 0.6 rad/s)
#   3. Complete pre-start safety banner (arm speed, wrist speed, rotation cap, hand_gap, hand.scaling).
#   4. Strict config home_q check for hand_gap/center configs (will not silently start from an unrelated READY pose).
#   5. Read-only Allegro Hand fault bitmask (0x0066) + motor temperature + port 502 check before torque enable.
#   6. Post-run summary includes tools/eval_retarget_run.py and writes $LOG/summary.txt.
#
# Usage:
#   tools/run_teleop_real_v6.sh --preflight [--config config/teleop_center_rot_v3.yaml]
#   tools/run_teleop_real_v6.sh r_s1 --stage 1 --big
#   tools/run_teleop_real_v6.sh r_s2 --stage 2 --big
#   tools/run_teleop_real_v6.sh r_s3 --stage 3 --big
#   tools/run_teleop_real_v6.sh r_s4 --stage 4 --big
#   tools/run_teleop_real_v6.sh r_s5 --stage 5 --big
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

PREFLIGHT_ONLY=false
TAG=""
ARMS=dry HANDS=mock DURATION=60 RVIZ=true SHOW=none RPS_MODE=fair CONFIG=config/teleop_same_15cm.yaml ARM_SPEED= SIDES=position DEPTH=true BIG=false

if [ $# -eq 0 ]; then
  sed -n '2,25p' "$0" | sed 's/^# \?//'
  exit 2
fi
if [[ "$1" != -* ]]; then
  TAG="$1"; shift
fi

while [ $# -gt 0 ]; do
  case "$1" in
    --preflight) PREFLIGHT_ONLY=true ;;
    --stage)
      case "$2" in
        1) ARMS=dry;  HANDS=mock; CONFIG=config/teleop_same_15cm.yaml ;;
        2) ARMS=dry;  HANDS=both; CONFIG=config/teleop_same_15cm.yaml ;;
        3) ARMS=real; HANDS=both; CONFIG=config/teleop_same_15cm.yaml ;;
        4) ARMS=real; HANDS=both; CONFIG=config/teleop_center_rot_v2.yaml ;;
        5) ARMS=real; HANDS=both; CONFIG=config/teleop_center_rot_v3.yaml ;;
        *) echo "[!] --stage must be 1, 2, 3, 4 or 5"; exit 2 ;;
      esac
      shift ;;
    --arms) ARMS="$2"; shift ;;
    --hands) HANDS="$2"; shift ;;
    --duration) DURATION="$2"; shift ;;
    --no-rviz) RVIZ=false ;;
    --big) BIG=true ;;
    --no-depth) DEPTH=false ;;
    --show) SHOW="$2"; shift ;;
    --config) CONFIG="$2"; shift ;;
    --arm-speed) ARM_SPEED="$2"; shift ;;
    --sides) SIDES="$2"; shift ;;
    --rps-mode) RPS_MODE="$2"; shift ;;
    -h|--help) sed -n '2,25p' "$0" | sed 's/^# \?//'; exit 0 ;;
    *) echo "[!] unknown option $1"; exit 2 ;;
  esac
  shift
done

case "$SHOW/$RPS_MODE" in none/*|rps/fair|rps/reader) ;; *) echo "[!] --show none|rps, --rps-mode fair|reader"; exit 2 ;; esac
case "$ARMS" in sim|dry|real) ;; *) echo "[!] --arms must be sim, dry or real"; exit 2 ;; esac
case "$HANDS" in mock) REAL_HANDS=() ;; left|right) REAL_HANDS=("$HANDS") ;; both) REAL_HANDS=(left right) ;;
  *) echo "[!] --hands must be mock, left, right or both"; exit 2 ;; esac

HAND_REPO="${ALLEGRO_TELEOP_DIR:-$HOME/allegro_vision_teleop}"
CONFIG="$(realpath "$CONFIG")"

unset CONDA_EXE _CONDA_EXE _CONDA_ROOT CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH VIRTUAL_ENV
set +u
source /opt/ros/jazzy/setup.bash
source "$HOME/v6f_manuse_teleoperation/install/setup.bash"
[ -f "$HOME/xarm_ws/install/setup.bash" ] && source "$HOME/xarm_ws/install/setup.bash"
set -u
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}" RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
ARM_PY="$REPO/.venv-arm/bin/python"
VISION_PY="$REPO/.venv-vision/bin/python"

if [ "$PREFLIGHT_ONLY" = true ]; then
  if [ ${#REAL_HANDS[@]} -gt 0 ]; then
    "$ARM_PY" tools/relax_hands.py --hands "$HANDS" >/dev/null 2>&1 || true
  fi
  PF_ARGS=(--config "$CONFIG" --hands "$HANDS")
  [ "$DEPTH" = false ] && PF_ARGS+=(--no-depth)
  [ -n "$ARM_SPEED" ] && PF_ARGS+=(--arm-speed "$ARM_SPEED")
  exec "$ARM_PY" tools/preflight_real_v3.py "${PF_ARGS[@]}"
fi

[ -n "$TAG" ] || { echo "[!] missing <tag> (or pass --preflight)"; exit 2; }
LOG="$REPO/data/runs/$TAG"
[ ! -e "$LOG" ] || { echo "[!] $LOG exists; pick another tag"; exit 1; }
mkdir -p "$LOG"

LIMITS="$("$ARM_PY" tools/preflight_real_v3.py --config "$CONFIG" ${ARM_SPEED:+--arm-speed "$ARM_SPEED"} --limits-only)"
REQUIRE_EXACT_HOME="$(python3 -c 'import sys, yaml; c = yaml.safe_load(open(sys.argv[1])); print("true" if c.get("require_home") or "hand_gap" in c else "false")' "$CONFIG")"

echo "[1/4] camera"
USB="$("$VISION_PY" -c 'from vision import camera_roles; print(camera_roles.usb())')"
[[ "$USB" == 3* || "$DEPTH" = false ]] || { echo "[!] RealSense on USB '$USB': it must be on USB 3 (cable and port), or run with --no-depth"; exit 1; }
"$VISION_PY" tools/measure_camera_tilt.py --out "$LOG/ego_camera.yaml" > "$LOG/camera_tilt.txt" 2>&1 \
  || { cat "$LOG/camera_tilt.txt"; echo "[!] could not measure the camera tilt"; exit 1; }
echo "  USB $USB; $(grep -E '^(pitch_down_deg|roll_deg|yaw_deg)' "$LOG/ego_camera.yaml" | tr '\n' ' ')"
if [ "$SIDES" = position ] && "$VISION_PY" -c 'import sys; from vision import camera_roles as c
sys.exit(0 if abs((float(c.cameras().get("hand_yaw_deg", 0)) + 180) % 360 - 180) > 90 else 1)'; then
  SIDES=tracked; echo "  hand camera faces the operator: left and right from the hand itself (--sides tracked)"
fi

echo "[2/4] arms: $ARMS ($LIMITS)"
if [ "$ARMS" != sim ]; then
  read_arms() {
    POSE="$("$ARM_PY" tools/check_pose_v2.py 2>&1)" || true
    echo "$POSE" > "$LOG/check_pose.txt"
    STARTS="$(echo "$POSE" | python3 -c '
import re, sys, math, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
exact = sys.argv[2] == "true"
HOME = {s: [math.degrees(v) for v in q] for s, q in cfg["home_q"].items()}
text = sys.stdin.read()
for side in ("left", "right"):
    m = re.search(side + r": state (\d+), error (\d+).*?joints deg\s+\[([^\]]*)\].*?-> (\S+)", text, re.S)
    if not m: print(" ", side, "unread"); continue
    q = [float(v) for v in m.group(3).split(",")]
    home = max(abs(a - b) for a, b in zip(q, HOME[side])) < 2.0
    if home:
        where = "HOME"
    elif not exact and m.group(4) == "READY":
        where = "READY"
    else:
        where = "no"
    print(" ", side, f"error {m.group(2)}", where if m.group(2) == "0" else "no")
' "$CONFIG" "$REQUIRE_EXACT_HOME")"
    echo "$STARTS"
  }
  read_arms
  if echo "$STARTS" | grep -qvE " (READY|HOME)$" && ! echo "$STARTS" | grep -qE "unread|error [1-9]"; then
    if [[ "$REQUIRE_EXACT_HOME" == true && "$(basename "$CONFIG")" =~ ^show_(follow|wrist)(_v2)?\.yaml$ ]]; then
      "$ARM_PY" tools/return_show_home_v3.py --config "$CONFIG"
    else
      echo "  The arms are not at this config's start pose. Plan:"
      "$ARM_PY" tools/home_arms.py --config "$CONFIG" | sed "s/^/    /"
      read -r -p "  Type 'home' to move both arms there at 10 deg/s, left first: " ANSWER
      [ "$ANSWER" = home ] || { echo "not started"; exit 1; }
      /usr/bin/python3 tools/robot_connections.py
      "$ARM_PY" tools/home_arms.py --config "$CONFIG" --enable | grep -E "done|home|failed" | sed "s/^/    /"
    fi
    read_arms
  fi
  if echo "$STARTS" | grep -qvE " (READY|HOME)$"; then
    echo "[!] both arms must be at the config's start pose with no error; not starting"; exit 1
  fi
fi

echo "[3/4] hands: $HANDS"
if [ ${#REAL_HANDS[@]} -gt 0 ]; then
  # Release any orphaned servo torque left ON by FW 0x0103 after an earlier stop (safe: torque OFF only)
  "$ARM_PY" tools/relax_hands.py --hands "$HANDS" || true
  "$ARM_PY" tools/preflight_real_v3.py --config "$CONFIG" --hands "$HANDS" \
    --skip-camera --skip-arms --skip-ros --json "$LOG/preflight_hands.json" \
    || { echo "[!] hand preflight failed (fault bitmask / overheat / port 502 busy); see $LOG/preflight_hands.json"; exit 1; }
fi

# Reject an already-running pipeline on the same domain before launching
ACTIVE_NODES="$(ros2 node list --no-daemon --spin-time 1 2>/dev/null || true)"
if grep -Eq '^/(left|right)/' <<<"$ACTIVE_NODES"; then
  echo "[!] Another /(left|right)/ pipeline is already active on ROS_DOMAIN_ID=$ROS_DOMAIN_ID; stop it first."
  exit 1
fi

if [ "$ARMS" = real ] || [ ${#REAL_HANDS[@]} -gt 0 ]; then
  echo
  echo "  [REAL HARDWARE CONFIRMATION]"
  echo "  Config : $(basename "$CONFIG")"
  echo "  Limits : $LIMITS"
  if [ "$ARMS" = real ]; then
    if [ "$DURATION" = "0" ]; then
      echo "  - REAL xArm7 ARMS WILL MOVE continuously until you press '시연 종료' (Ctrl-C)."
    else
      echo "  - REAL xArm7 ARMS WILL MOVE for $DURATION s."
    fi
  fi
  [ ${#REAL_HANDS[@]} -gt 0 ] && echo "  - REAL ALLEGRO HAND(S) WILL MOVE: ${REAL_HANDS[*]} (fingers straighten on driver start)."
  echo "  Keep the E-stop within reach, keep hands 0.35-0.60 m from the camera, and clear the table."
  read -r -p "  Type 'yes' to start: " ANSWER
  [ "$ANSWER" = yes ] || { echo "not started"; exit 1; }
  /usr/bin/python3 tools/robot_connections.py
fi

echo "[4/4] start: show both hands to the camera (logs in $LOG)"
"$ARM_PY" tools/record_run_v3.py > "$LOG/record.csv" 2> "$LOG/record.log" & REC=$!
WATCH=""
if [ "$DURATION" != "0" ]; then
  ( for _ in $(seq 60); do sleep 0.5; grep -q "_wrist," "$LOG/record.csv" && exit 0; done
    echo "[!] no wrist pose in 30 s; stopping"; kill -INT "$(cat "$LOG/launch.pid")" ) & WATCH=$!
fi
"$VISION_PY" tools/record_stage.py --out "$LOG" > "$LOG/stage.log" 2>&1 & STAGE=$!
"$VISION_PY" tools/record_hand_video.py --out "$LOG" > "$LOG/hand_video.log" 2>&1 & HANDVID=$!
RELAXED_ON_EXIT=false
cleanup_run() {
  kill -TERM ${REC:-} ${WATCH:-} ${STAGE:-} ${HANDVID:-} 2>/dev/null || true
  if [ "$RELAXED_ON_EXIT" = false ] && [ ${#REAL_HANDS[@]} -gt 0 ]; then
    RELAXED_ON_EXIT=true
    for _ in 1 2 3 4 5; do
      ss -tn state established 2>/dev/null | grep -q ":502 " || break
      sleep 0.3
    done
    "$ARM_PY" tools/relax_hands.py --hands "$HANDS" >/dev/null 2>&1 || true
  fi
}
trap cleanup_run EXIT
STATUS=0
LAUNCH_ENV=()
if [ ${#REAL_HANDS[@]} -gt 0 ]; then
  MODBUS_SO="$REPO/hand/libmodbus_recovery.so"
  if [ ! -f "$MODBUS_SO" ] && [ -f "$REPO/hand/modbus_recovery.c" ]; then
    gcc -O2 -shared -fPIC "$REPO/hand/modbus_recovery.c" -o "$MODBUS_SO" -ldl 2>/dev/null || true
  fi
  if [ -f "$MODBUS_SO" ]; then
    LAUNCH_ENV=(env "LD_PRELOAD=${MODBUS_SO}${LD_PRELOAD:+:$LD_PRELOAD}")
  fi
fi
"${LAUNCH_ENV[@]}" bash -c 'echo $$ > "$1/launch.pid"; shift; exec ros2 launch "$@"' _ "$LOG" launch/teleop_real_v4.launch.py \
  show:="$SHOW" rps_mode:="$RPS_MODE" config:="$CONFIG" sides:="$SIDES" depth:="$DEPTH" big:="$BIG" \
  ${ARM_SPEED:+arm_speed:="$ARM_SPEED"} \
  arms:="$([ "$ARMS" = real ] && echo true || echo "$ARMS")" hands:="$HANDS" camera:="$LOG/ego_camera.yaml" \
  duration:="$DURATION" rviz:="$RVIZ" hand_repo:="$HAND_REPO" 2>&1 \
  | tee "$LOG/launch.log" | grep --line-buffered -vE "pal_statistics|FIFO RT" || STATUS=$?
kill -TERM $REC ${WATCH:+$WATCH} $STAGE $HANDVID 2>/dev/null || true
wait $REC $STAGE $HANDVID 2>/dev/null || true
if [ "$RELAXED_ON_EXIT" = false ] && [ ${#REAL_HANDS[@]} -gt 0 ]; then
  RELAXED_ON_EXIT=true
  sleep 0.4
  "$ARM_PY" tools/relax_hands.py --hands "$HANDS" || true
fi
[ ! -s "$LOG/stage.mp4" ] || echo "stage camera: $LOG/stage.mp4, stills in $LOG/stage/"

{
  echo
  echo "== summary ($LOG/record.csv)"
  "$ARM_PY" tools/analyze_run.py "$LOG/record.csv" || true
  echo "== wrist orientation"
  "$ARM_PY" tools/analyze_wrist_rotation.py "$LOG/record.csv" || true
  echo "== hand retargeting"
  "$ARM_PY" tools/eval_retarget_run.py "$LOG" || true
  grep -hE "round (starts|over)" "$LOG/launch.log" | sed "s/^.*rps_show\]: /  /" || true
  grep -hE "outside the box [1-9]|controller error|Traceback" "$LOG/launch.log" | tail -n 5 || true
} | tee "$LOG/summary.txt"

if ss -tn state established | grep -q ":502 "; then
  echo "[!] a hand connection (port 502) is still open: check for a leftover ros2_control_node"
fi
