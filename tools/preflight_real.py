#!/usr/bin/env python3
"""
preflight_real.py — Read-only preflight checker before running real xArm7 arms + Allegro Hand V6.

Sends NO motion, mode, or torque commands to any robot. Checks, in order:
  1. Config safety summary (arm speed 1-4, wrist speed 5-7, rotation mode, radius, scale,
     excursion box, hand_gap, hand speed cap, hand.scaling).
  2. Hand camera USB type (USB 3 required unless --no-depth) and camera yaw role.
  3. xArm7 arms (from config/robots.local.yaml): controller error, state, current joints vs
     the config's home_q (AT_CONFIG_HOME / HOMEABLE <= 90 deg / NEEDS_MANUAL_MOVE > 90 deg),
     singularity margins, and whether current FK y is inside the config's hand_gap y_range.
  4. Allegro Hand V6 (from config/robots.local.yaml): port 502 not already occupied, Modbus
     TCP identity (firmware & left/right match), hardware fault bitmask (0x0066: Overload,
     Shock, Overheat, Voltage, FingerCommErr, FingerFault), 20 motor temperatures (0x0040),
     and 20 joint encoder readings (0x0000).
  5. Active ROS 2 graph conflict check on ROS_DOMAIN_ID (default 42).

No IP addresses or serial numbers are stored in this file; they are read from
config/robots.local.yaml and config/cameras.local.yaml (both git-ignored) and redacted in
JSON output.

Usage:
  .venv-arm/bin/python tools/preflight_real.py --config config/teleop_same_15cm.yaml --hands both
  .venv-arm/bin/python tools/preflight_real.py --config config/teleop_center_rot_v3.yaml --hands both --json data/results/preflight.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
SIDES = ("left", "right")
HAND_PORT = 502
PUL2RAD = (2.0 * math.pi) / 4096.0
FINGER_NAMES = ("Thumb", "Index", "Middle", "Ring", "Little")

# Thermal thresholds (degC) for Allegro Hand V6 motors
TEMP_WARN_C = 55
TEMP_FAIL_C = 65
# Arm pose thresholds (deg)
HOME_TOL_DEG = 2.0
MAX_AUTO_HOME_DEG = 90.0


# ── Pure evaluation helpers (unit-tested without hardware) ───────────────────

def decode_hand_faults(raw_status: int) -> list[str]:
    """Decode Allegro Hand V6 register 0x0066 (GET_JOINT_STATUS) bitmask."""
    raw = int(raw_status) & 0x3FFF
    if raw == 0:
        return []
    flags: list[str] = []
    for bit, name in ((0, "Overload"), (1, "ElectricalShock"), (2, "Overheat"), (3, "InputVoltage")):
        if raw & (1 << bit):
            flags.append(name)
    for idx, finger in enumerate(FINGER_NAMES):
        if raw & (1 << (4 + idx)):
            flags.append(f"{finger}CommErr")
    for idx, finger in enumerate(FINGER_NAMES):
        if raw & (1 << (9 + idx)):
            flags.append(f"{finger}Fault")
    return flags


def summarize_config(cfg: dict[str, Any], arm_speed_override: float | None = None) -> dict[str, Any]:
    """Extract safety-relevant limits and warnings from a teleop YAML config."""
    follow = cfg.get("follow", {})
    bridge = cfg.get("bridge", {})
    hand = cfg.get("hand", {})

    arm_speed = float(arm_speed_override) if arm_speed_override is not None else float(bridge.get("max_joint_speed", follow.get("max_joint_speed", 0.3)))
    wrist_speed = bridge.get("wrist_joint_speed", follow.get("wrist_joint_speed"))
    wrist_speed_f = float(wrist_speed) if wrist_speed is not None else arm_speed
    uses_bridge_v4 = "wrist_joint_speed" in bridge

    position_only = bool(follow.get("position_only", True))
    max_rot_deg = None if position_only else float(follow.get("max_rotation_deg", 180.0))
    lateral_only = bool(follow.get("lateral_only", False))
    radius_m = float(follow.get("radius", 0.07))
    scale = float(follow.get("scale", 0.5))
    max_excursion = float(bridge.get("max_excursion", follow.get("joint_box", 0.3)))

    hand_gap = cfg.get("hand_gap")
    base_distance = cfg.get("base_distance")
    y_ranges: dict[str, tuple[float, float]] | None = None
    if hand_gap is not None and base_distance is not None:
        inner = (float(base_distance) - float(hand_gap)) / 2.0
        y_ranges = {"left": (-inner, 1.0), "right": (-1.0, inner)}

    scaling = hand.get("scaling")
    warnings: list[str] = []
    if scaling is None:
        warnings.append("hand.scaling is not fixed (auto-calibrates over first 5 s; 1.65 recommended)")
    if not position_only and max_rot_deg is not None and max_rot_deg > 60.0:
        warnings.append(f"follow.max_rotation_deg={max_rot_deg:.0f} deg is above 60 deg")
    if uses_bridge_v4:
        warnings.append(
            f"uses xarm_bridge_node_v4 (wrist joints 5-7 up to {wrist_speed_f:.2f} rad/s; verify dry run first)"
        )

    return {
        "radius_cm": round(radius_m * 100.0, 1),
        "scale": scale,
        "arm_speed_rad_s": arm_speed,
        "wrist_speed_rad_s": wrist_speed_f,
        "uses_bridge_v4": uses_bridge_v4,
        "max_excursion_rad": max_excursion,
        "position_only": position_only,
        "max_rotation_deg": max_rot_deg,
        "lateral_only": lateral_only,
        "hand_gap_m": float(hand_gap) if hand_gap is not None else None,
        "base_distance_m": float(base_distance) if base_distance is not None else None,
        "y_ranges": y_ranges,
        "hand_speed_rad_s": float(hand.get("max_joint_speed", 3.0)),
        "hand_alpha": float(hand.get("alpha", 0.25)),
        "hand_scaling": float(scaling) if scaling is not None else None,
        "warnings": warnings,
    }


def format_limits_line(summary: dict[str, Any]) -> str:
    """One-line human-readable safety summary for operator confirmation banners."""
    rot = "position-only" if summary["position_only"] else f"rot <= {summary['max_rotation_deg']:.0f} deg"
    if summary["lateral_only"]:
        rot += ", lateral-only"
    speed = (
        f"arm {summary['arm_speed_rad_s']:.2f} / wrist {summary['wrist_speed_rad_s']:.2f} rad/s"
        if summary["uses_bridge_v4"]
        else f"{summary['arm_speed_rad_s']:.2f} rad/s"
    )
    parts = [
        f"radius {summary['radius_cm']:.0f} cm",
        f"x{summary['scale']:g}",
        speed,
        f"box {summary['max_excursion_rad']:.2f} rad",
        rot,
    ]
    if summary["hand_gap_m"] is not None:
        parts.append(f"hand_gap {summary['hand_gap_m']:.2f} m")
    if summary["hand_scaling"] is not None:
        parts.append(f"hand scale {summary['hand_scaling']:.2f}")
    else:
        parts.append("hand scale auto")
    return ", ".join(parts)


def evaluate_arm_pose(
    side: str,
    joints_deg: list[float],
    home_q_rad: list[float],
    error_code: int,
    state: int,
    fk_y: float | None = None,
    y_range: tuple[float, float] | None = None,
    home_tol_deg: float = HOME_TOL_DEG,
    max_auto_home_deg: float = MAX_AUTO_HOME_DEG,
) -> dict[str, Any]:
    """Classify one xArm7's readiness relative to the chosen config's home_q and y_range."""
    q_now = np.asarray(joints_deg[:7], dtype=np.float64)
    q_home = np.degrees(np.asarray(home_q_rad[:7], dtype=np.float64))
    travel_deg = float(np.abs(q_now - q_home).max())

    issues: list[str] = []
    if error_code != 0:
        issues.append(f"controller error_code={error_code}")

    y_ok = True
    if y_range is not None and fk_y is not None:
        y_ok = bool(y_range[0] <= fk_y <= y_range[1])
        if not y_ok:
            issues.append(f"current FK y={fk_y:.3f} m is outside config y_range [{y_range[0]:.3f}, {y_range[1]:.3f}] m")

    if error_code != 0:
        status = "ERROR"
    elif travel_deg <= home_tol_deg and y_ok:
        status = "AT_CONFIG_HOME"
    elif travel_deg <= max_auto_home_deg:
        status = "HOMEABLE"
    else:
        status = "NEEDS_MANUAL_MOVE"
        issues.append(
            f"max joint distance to config home_q is {travel_deg:.1f} deg (> {max_auto_home_deg:.0f} deg auto-home limit)"
        )

    return {
        "side": side,
        "status": status,
        "ok": status == "AT_CONFIG_HOME",
        "blocker": status in ("ERROR", "NEEDS_MANUAL_MOVE"),
        "error_code": int(error_code),
        "state": int(state),
        "joints_deg": [round(float(v), 1) for v in q_now],
        "target_home_deg": [round(float(v), 1) for v in q_home],
        "max_travel_deg": round(travel_deg, 1),
        "fk_y_m": round(float(fk_y), 3) if fk_y is not None else None,
        "y_in_range": y_ok,
        "issues": issues,
    }


def evaluate_hand_health(
    expected_side: str,
    fw_ver: int,
    hand_type_val: int,
    joint_status_raw: int,
    motor_temps_c: list[int],
    positions_rad: list[float],
    port_busy: bool = False,
) -> dict[str, Any]:
    """Evaluate read-only Allegro Hand V6 telemetry for real-run readiness."""
    detected_side = "left" if hand_type_val == 0 else ("right" if hand_type_val == 1 else f"unknown({hand_type_val})")
    faults = decode_hand_faults(joint_status_raw)
    max_temp = max(motor_temps_c) if motor_temps_c else 0
    finite_pos = len(positions_rad) == 20 and all(math.isfinite(p) for p in positions_rad)

    blockers: list[str] = []
    warnings: list[str] = []
    if port_busy:
        blockers.append("port 502 already has an active TCP connection (stale ros2_control_node?)")
    if detected_side != expected_side:
        blockers.append(f"expected {expected_side} hand, hardware reported {detected_side}")
    if faults:
        blockers.append(f"hardware fault bitmask 0x{joint_status_raw:04X}: {', '.join(faults)}")
    if max_temp >= TEMP_FAIL_C:
        blockers.append(f"motor temperature {max_temp} C >= {TEMP_FAIL_C} C stop limit")
    elif max_temp >= TEMP_WARN_C:
        warnings.append(f"motor temperature {max_temp} C >= {TEMP_WARN_C} C warn threshold")
    if not finite_pos:
        blockers.append("invalid or incomplete 20-DOF encoder reading")

    return {
        "side": expected_side,
        "detected_side": detected_side,
        "firmware": f"0x{fw_ver:04X}",
        "joint_status_hex": f"0x{joint_status_raw:04X}",
        "faults": faults,
        "max_temp_c": int(max_temp),
        "pos_min_rad": round(min(positions_rad), 3) if finite_pos else None,
        "pos_max_rad": round(max(positions_rad), 3) if finite_pos else None,
        "ok": len(blockers) == 0,
        "blockers": blockers,
        "warnings": warnings,
    }


# ── Read-only hardware probes ────────────────────────────────────────────────

def _modbus_read_u16(sock: socket.socket, tid: int, addr: int, count: int) -> tuple[int, ...]:
    sock.sendall(struct.pack(">HHHBBHH", tid, 0, 6, 1, 3, addr, count))
    expected = 9 + 2 * count
    buf = bytearray()
    while len(buf) < expected:
        chunk = sock.recv(expected - len(buf))
        if not chunk:
            raise ConnectionError(f"short Modbus reply at 0x{addr:04X}")
        buf.extend(chunk)
    if buf[7] != 3:
        raise RuntimeError(f"Modbus exception func=0x{buf[7]:02X} at 0x{addr:04X}")
    return struct.unpack(f">{count}H", buf[9:expected])


def _modbus_read_s16(sock: socket.socket, tid: int, addr: int, count: int) -> tuple[int, ...]:
    raw = _modbus_read_u16(sock, tid, addr, count)
    return tuple(v - 65536 if v >= 32768 else v for v in raw)


def is_port_502_estab(ss_output: str, ip: str, port: int = HAND_PORT) -> bool:
    """Return True only if `ss -tn` shows an active ESTAB connection to ip:port (ignore FIN-WAIT-2/TIME-WAIT)."""
    needle = f"{ip}:{port}"
    for line in ss_output.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0] == "ESTAB" and parts[4] == needle:
            return True
    return False


def check_port_502_busy(ip: str) -> bool:
    try:
        out = subprocess.run(["ss", "-tn"], capture_output=True, text=True, timeout=2.0).stdout
        return is_port_502_estab(out, ip, HAND_PORT)
    except Exception:
        return False


def probe_hand(side: str, ip: str) -> dict[str, Any]:
    if check_port_502_busy(ip):
        return {
            "side": side,
            "ok": False,
            "blockers": ["port 502 already has an active TCP connection (stop existing ros2_control_node first)"],
            "warnings": [],
        }
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(1.5)
    try:
        sock.connect((ip, HAND_PORT))
        fw_ver, hand_type = _modbus_read_u16(sock, 1, 0x0070, 2)
        j_status = _modbus_read_u16(sock, 2, 0x0066, 1)[0]
        temps = list(_modbus_read_u16(sock, 3, 0x0040, 20))
        pulses = _modbus_read_s16(sock, 4, 0x0000, 20)
        pos_rad = [p * PUL2RAD for p in pulses]
        return evaluate_hand_health(side, fw_ver, hand_type, j_status, temps, pos_rad, port_busy=False)
    except Exception as exc:
        return {
            "side": side,
            "ok": False,
            "blockers": [f"Modbus TCP read failed: {exc}"],
            "warnings": [],
        }
    finally:
        sock.close()


def probe_camera(need_depth: bool) -> dict[str, Any]:
    cam_yaml = REPO / "config" / "cameras.local.yaml"
    cam_cfg = (yaml.safe_load(cam_yaml.read_text()) or {}) if cam_yaml.is_file() else {}
    yaw_deg = float(cam_cfg.get("hand_yaw_deg", 0.0))
    vision_py = REPO / ".venv-vision" / "bin" / "python"
    py = str(vision_py) if vision_py.exists() else sys.executable
    try:
        usb = subprocess.run(
            [py, "-c", "from vision import camera_roles; print(camera_roles.usb())"],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            timeout=5.0,
        ).stdout.strip()
    except Exception as exc:
        usb = f"error:{exc}"

    blockers: list[str] = []
    warnings: list[str] = []
    if usb == "none" or usb.startswith("error:"):
        blockers.append(f"hand camera not detected ({usb})")
    elif need_depth and not usb.startswith("3"):
        blockers.append(f"RealSense is on USB {usb} (depth mode needs USB 3, or pass --no-depth)")
    if not cam_yaml.is_file():
        warnings.append("config/cameras.local.yaml absent (run tools/setup_cameras.py if two cameras are connected)")

    faces_operator = abs((yaw_deg + 180.0) % 360.0 - 180.0) > 90.0
    return {
        "usb": usb,
        "hand_yaw_deg": yaw_deg,
        "has_stage_camera": bool(cam_cfg.get("stage")),
        "auto_sides": "tracked" if faces_operator else "position",
        "ok": len(blockers) == 0,
        "blockers": blockers,
        "warnings": warnings,
    }


def probe_arms(cfg: dict[str, Any], cfg_summary: dict[str, Any]) -> dict[str, Any]:
    robots_yaml = REPO / "config" / "robots.local.yaml"
    if not robots_yaml.is_file():
        return {"ok": False, "blockers": ["config/robots.local.yaml not found"], "arms": {}}
    arm_ips = (yaml.safe_load(robots_yaml.read_text()) or {}).get("xarm", {})

    sys.path.insert(0, str(REPO))
    try:
        from arm.ik_v2 import DiffIK  # noqa: E402
        from xarm.wrapper import XArmAPI  # noqa: E402
    except Exception as exc:
        return {
            "ok": False,
            "blockers": [f"run with .venv-arm/bin/python to probe xArm7 arms ({exc})"],
            "arms": {},
        }

    ik = DiffIK()
    results: dict[str, Any] = {}
    blockers: list[str] = []
    y_ranges = cfg_summary.get("y_ranges") or {}

    for side in SIDES:
        ip = arm_ips.get(side)
        if not ip:
            results[side] = {"side": side, "status": "ERROR", "ok": False, "blocker": True, "issues": ["missing IP in robots.local.yaml"]}
            blockers.append(f"{side} arm IP missing in config/robots.local.yaml")
            continue
        arm = XArmAPI(ip, is_radian=True)
        try:
            if not arm.connected:
                results[side] = {"side": side, "status": "ERROR", "ok": False, "blocker": True, "issues": ["could not connect"]}
                blockers.append(f"{side} arm unreachable")
                continue
            code, q = arm.get_servo_angle(is_radian=True, is_real=True)
            if code != 0 or q is None:
                results[side] = {"side": side, "status": "ERROR", "ok": False, "blocker": True, "issues": [f"get_servo_angle code={code}"]}
                blockers.append(f"{side} arm failed to read joints (code={code})")
                continue
            q_rad = np.array(q[:7], dtype=np.float64)
            fk_p = ik.fk(q_rad)[0]
            res = evaluate_arm_pose(
                side=side,
                joints_deg=np.degrees(q_rad).tolist(),
                home_q_rad=cfg["home_q"][side],
                error_code=int(arm.error_code),
                state=int(arm.state),
                fk_y=float(fk_p[1]),
                y_range=y_ranges.get(side),
            )
            results[side] = res
            if res["blocker"]:
                blockers.extend(f"{side}: {msg}" for msg in res["issues"])
        finally:
            arm.disconnect()

    return {
        "ok": len(blockers) == 0,
        "all_at_home": all(r.get("status") == "AT_CONFIG_HOME" for r in results.values()),
        "needs_homing": any(r.get("status") == "HOMEABLE" for r in results.values()),
        "blockers": blockers,
        "arms": results,
    }


def check_active_ros_nodes() -> dict[str, Any]:
    domain = os.environ.get("ROS_DOMAIN_ID", "42")
    try:
        env = dict(os.environ)
        env.setdefault("ROS_DOMAIN_ID", domain)
        env.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
        out = subprocess.run(
            ["ros2", "node", "list", "--no-daemon", "--spin-time", "1"],
            capture_output=True,
            text=True,
            timeout=5.0,
            env=env,
        ).stdout.splitlines()
        active = [n.strip() for n in out if n.strip().startswith(("/left/", "/right/"))]
    except Exception:
        active = []
    return {
        "ros_domain_id": domain,
        "active_robot_nodes": active,
        "ok": len(active) == 0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=REPO / "config" / "teleop_same_15cm.yaml")
    p.add_argument("--hands", choices=["mock", "left", "right", "both"], default="both")
    p.add_argument("--arm-speed", type=float, default=None)
    p.add_argument("--no-depth", action="store_true")
    p.add_argument("--skip-camera", action="store_true")
    p.add_argument("--skip-arms", action="store_true")
    p.add_argument("--skip-hands", action="store_true")
    p.add_argument("--skip-ros", action="store_true")
    p.add_argument("--limits-only", action="store_true", help="print only the one-line safety limits summary")
    p.add_argument("--json", type=Path, default=None, help="write structured preflight report JSON (IPs redacted)")
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    cfg_summary = summarize_config(cfg, arm_speed_override=args.arm_speed)
    if args.limits_only:
        print(format_limits_line(cfg_summary))
        return

    report: dict[str, Any] = {
        "config": str(args.config),
        "limits_line": format_limits_line(cfg_summary),
        "config_summary": cfg_summary,
    }
    hard_fail = False

    print("================================================================")
    print(" Bimanual Real-Hardware Preflight (READ-ONLY — zero motion)")
    print(f" Config : {args.config.name}")
    print(f" Limits : {report['limits_line']}")
    for w in cfg_summary["warnings"]:
        print(f"   [WARN] {w}")
    print("================================================================")

    if not args.skip_camera:
        cam = probe_camera(need_depth=not args.no_depth)
        report["camera"] = cam
        print(f"[1] Camera : USB={cam['usb']}, yaw={cam['hand_yaw_deg']:.1f} deg, stage={cam['has_stage_camera']}, sides={cam['auto_sides']} -> {'OK' if cam['ok'] else 'FAIL'}")
        for b in cam["blockers"]:
            print(f"    [FAIL] {b}")
        for w in cam["warnings"]:
            print(f"    [WARN] {w}")
        hard_fail = hard_fail or (not cam["ok"])

    if not args.skip_arms:
        arms_res = probe_arms(cfg, cfg_summary)
        report["arms"] = arms_res
        print(f"[2] xArm7  : {'OK' if arms_res['ok'] else 'FAIL'}"
              + (" (homing needed before start)" if arms_res.get("needs_homing") and arms_res["ok"] else ""))
        for side, info in arms_res.get("arms", {}).items():
            print(f"    {side:5s}: {info['status']} | err={info.get('error_code')} state={info.get('state')} | max_travel={info.get('max_travel_deg')} deg | fk_y={info.get('fk_y_m')} m")
            for issue in info.get("issues", []):
                print(f"           -> {issue}")
        for b in arms_res.get("blockers", []):
            print(f"    [FAIL] {b}")
        hard_fail = hard_fail or (not arms_res["ok"])

    if not args.skip_hands and args.hands != "mock":
        robots_yaml = REPO / "config" / "robots.local.yaml"
        hand_ips = ((yaml.safe_load(robots_yaml.read_text()) or {}).get("allegro", {})
                    if robots_yaml.is_file() else {})
        want_sides = SIDES if args.hands == "both" else (args.hands,)
        hands_res: dict[str, Any] = {}
        print(f"[3] Hands  : checking {', '.join(want_sides)}")
        for side in want_sides:
            ip = hand_ips.get(side)
            if not ip:
                hands_res[side] = {"side": side, "ok": False, "blockers": [f"allegro.{side} missing in config/robots.local.yaml"], "warnings": []}
            else:
                hands_res[side] = probe_hand(side, ip)
            hr = hands_res[side]
            tag = "OK" if hr["ok"] else "FAIL"
            extra = f"FW={hr.get('firmware', '?')} status={hr.get('joint_status_hex', '?')} maxT={hr.get('max_temp_c', '?')}C"
            print(f"    {side:5s}: {tag} | {extra}")
            for b in hr.get("blockers", []):
                print(f"           [FAIL] {b}")
            for w in hr.get("warnings", []):
                print(f"           [WARN] {w}")
            hard_fail = hard_fail or (not hr["ok"])
        report["hands"] = hands_res

    if not args.skip_ros:
        ros_res = check_active_ros_nodes()
        report["ros"] = ros_res
        print(f"[4] ROS 2  : domain={ros_res['ros_domain_id']}, active /(left|right)/ nodes={len(ros_res['active_robot_nodes'])} -> {'OK' if ros_res['ok'] else 'FAIL'}")
        if not ros_res["ok"]:
            print(f"    [FAIL] Active nodes found: {ros_res['active_robot_nodes'][:6]}")
            hard_fail = True

    report["overall_ok"] = not hard_fail
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[*] Saved report to {args.json}")

    print("================================================================")
    print(" RESULT:", "READY FOR NEXT STAGE" if not hard_fail else "BLOCKED — fix [FAIL] items before enabling real hardware")
    print("================================================================")
    if hard_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
