#!/usr/bin/env python3
"""
preflight_real_v3.py — tools/preflight_real_v2.py with latched idle-Overload handling for FW 0x0103.

Difference from v2 (v1 and v2 are kept untouched):
  - Reads Modbus coil 0x0000 (TORQUE_ENABLE) alongside 0x0066 (GET_JOINT_STATUS) and 0x0040 (temps).
  - If a hand reports ONLY latched Overload (0x0001) with NO ElectricalShock/Overheat/InputVoltage/
    FingerCommErr/FingerFault AND torque_enabled == False AND max_temp < 55 C, it emits a [WARN]
    instead of hard-blocking startup (FW 0x0103 keeps bit 0 latched while torque is off until
    torque is re-enabled or power-cycled).
  - Active overload (torque ON), high temperature (>= 55 C with Overload or >= 65 C alone), or ANY
    other fault bit still hard-blocks startup.
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import struct
import sys
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import preflight_real_v2 as v2  # noqa: E402

HAND_PORT = v2.HAND_PORT
PUL2RAD = v2.PUL2RAD
SIDES = v2.SIDES
TEMP_WARN_C = v2.TEMP_WARN_C
TEMP_FAIL_C = v2.TEMP_FAIL_C


def _modbus_read_coil0(sock: socket.socket, tid: int) -> bool | None:
    """Read Modbus coil 0x0000 (TORQUE_ENABLE) via FC01."""
    try:
        sock.sendall(struct.pack(">HHHBBHH", tid, 0, 6, 1, 1, 0x0000, 1))
        buf = sock.recv(32)
        if len(buf) >= 10 and buf[7] == 1:
            return bool(buf[9] & 0x01)
    except Exception:
        pass
    return None


def evaluate_hand_health_v3(
    expected_side: str,
    fw_ver: int,
    hand_type_val: int,
    joint_status_raw: int,
    motor_temps_c: list[int],
    positions_rad: list[float],
    port_busy: bool = False,
    torque_enabled: bool | None = None,
) -> dict[str, Any]:
    """Evaluate read-only Allegro Hand V6 telemetry, distinguishing stale latched Overload from hard faults."""
    detected_side = "left" if hand_type_val == 0 else ("right" if hand_type_val == 1 else f"unknown({hand_type_val})")
    faults = v2.decode_hand_faults(joint_status_raw)
    max_temp = max(motor_temps_c) if motor_temps_c else 0
    finite_pos = len(positions_rad) == 20 and all(math.isfinite(p) for p in positions_rad)

    blockers: list[str] = []
    warnings: list[str] = []
    if port_busy:
        blockers.append("port 502 already has an active TCP connection (stop existing ros2_control_node first)")
    if detected_side != expected_side:
        blockers.append(f"expected {expected_side} hand, hardware reported {detected_side}")

    only_overload = (int(joint_status_raw) & 0x3FFF) == 0x0001
    if faults:
        if only_overload and torque_enabled is False and max_temp < TEMP_WARN_C:
            warnings.append(
                f"latched Overload (0x0001) while torque is OFF ({max_temp} C) — check fingers are unobstructed"
            )
        else:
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
        "torque_enabled": torque_enabled,
        "joint_status_hex": f"0x{joint_status_raw:04X}",
        "faults": faults,
        "max_temp_c": int(max_temp),
        "pos_min_rad": round(min(positions_rad), 3) if finite_pos else None,
        "pos_max_rad": round(max(positions_rad), 3) if finite_pos else None,
        "ok": len(blockers) == 0,
        "blockers": blockers,
        "warnings": warnings,
    }


def probe_hand_v3(side: str, ip: str) -> dict[str, Any]:
    if v2.check_port_502_busy(ip):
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
        fw_ver, hand_type = v2._modbus_read_u16(sock, 1, 0x0070, 2)
        j_status = v2._modbus_read_u16(sock, 2, 0x0066, 1)[0]
        temps = list(v2._modbus_read_u16(sock, 3, 0x0040, 20))
        pulses = v2._modbus_read_s16(sock, 4, 0x0000, 20)
        torque_on = _modbus_read_coil0(sock, 5)
        pos_rad = [p * PUL2RAD for p in pulses]
        return evaluate_hand_health_v3(
            side, fw_ver, hand_type, j_status, temps, pos_rad, port_busy=False, torque_enabled=torque_on
        )
    except Exception as exc:
        return {
            "side": side,
            "ok": False,
            "blockers": [f"Modbus TCP read failed: {exc}"],
            "warnings": [],
        }
    finally:
        sock.close()


v2.evaluate_hand_health = evaluate_hand_health_v3
v2.probe_hand = probe_hand_v3

if __name__ == "__main__":
    v2.main()
