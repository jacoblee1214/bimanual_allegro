#!/usr/bin/env python3
"""relax_hands.py — Safely set TORQUE_ENABLE coil (0x0000) to 0 on idle Allegro Hand V6 units.

Why this exists:
  When ros2_control_node shuts down on left hand FW 0x0103, servo torque can remain ON
  (coil 0x0000 == 1), leaving motors pushing against mechanical stops at up to 200 mA and
  heating up (50+ C) while no controller is connected.

  This tool refuses to touch a hand if port 502 has an active ESTAB connection (another node
  owns it). Otherwise it writes Modbus FC05 coil 0x0000 = 0 (torque OFF), releasing all motors
  safely without sending any position command.
"""
from __future__ import annotations

import argparse
import socket
import struct
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

from preflight_real_v2 import check_port_502_busy  # noqa: E402

HAND_PORT = 502


def relax_one(side: str, ip: str) -> bool:
    if check_port_502_busy(ip):
        print(f"[!] {side}: port 502 is in use (ESTAB); refusing to touch", file=sys.stderr)
        return False
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(1.5)
    try:
        sock.connect((ip, HAND_PORT))
        # FC05 Write Single Coil: addr=0x0000 (TORQUE_ENABLE), value=0x0000 (OFF)
        sock.sendall(struct.pack(">HHHBBHH", 1, 0, 6, 1, 5, 0x0000, 0x0000))
        resp = sock.recv(32)
        ok = len(resp) >= 12 and resp[7] == 5
        print(f"[{'OK' if ok else 'WARN'}] {side}: TORQUE_ENABLE -> OFF")
        return ok
    except Exception as exc:
        print(f"[!] {side}: relax failed ({exc})", file=sys.stderr)
        return False
    finally:
        sock.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hands", choices=["left", "right", "both"], default="both")
    args = p.parse_args()

    robots = yaml.safe_load((REPO / "config" / "robots.local.yaml").read_text())
    hand_ips = robots.get("allegro", {})
    sides = ("left", "right") if args.hands == "both" else (args.hands,)
    for side in sides:
        ip = hand_ips.get(side)
        if ip:
            relax_one(side, ip)


if __name__ == "__main__":
    main()
