"""Unit tests for tools/preflight_real.py — pure logic only, no robot or camera needed."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from tools.preflight_real import (
    decode_hand_faults,
    evaluate_arm_pose,
    evaluate_hand_health,
    format_limits_line,
    is_port_502_estab,
    summarize_config,
)

REPO = Path(__file__).resolve().parents[1]


def test_decode_hand_faults_zero_and_bits():
    assert decode_hand_faults(0x0000) == []
    assert decode_hand_faults(0x0001) == ["Overload"]
    assert decode_hand_faults(0x0005) == ["Overload", "Overheat"]
    assert decode_hand_faults(0x0210) == ["ThumbCommErr", "ThumbFault"]
    # Upper reserved bits 14-15 are ignored (masked with 0x3FFF)
    assert decode_hand_faults(0xC000) == []


def test_evaluate_hand_health_healthy_and_blockers():
    ok = evaluate_hand_health("left", 0x0103, 0, 0x0000, [38] * 20, [0.0] * 20)
    assert ok["ok"] is True
    assert ok["faults"] == []

    wrong_side = evaluate_hand_health("left", 0x0300, 1, 0x0000, [38] * 20, [0.0] * 20)
    assert wrong_side["ok"] is False
    assert any("expected left" in b for b in wrong_side["blockers"])

    overload = evaluate_hand_health("left", 0x0103, 0, 0x0001, [40] * 20, [0.0] * 20)
    assert overload["ok"] is False
    assert "Overload" in overload["faults"]

    hot = evaluate_hand_health("right", 0x0300, 1, 0x0000, [35] * 19 + [66], [0.0] * 20)
    assert hot["ok"] is False
    assert any("temperature" in b for b in hot["blockers"])

    warm = evaluate_hand_health("right", 0x0300, 1, 0x0000, [35] * 19 + [58], [0.0] * 20)
    assert warm["ok"] is True
    assert len(warm["warnings"]) == 1

    busy = evaluate_hand_health("left", 0x0103, 0, 0x0000, [38] * 20, [0.0] * 20, port_busy=True)
    assert busy["ok"] is False


def test_is_port_502_estab_ignores_fin_wait_and_time_wait():
    sample = (
        "State      Recv-Q Send-Q Local Address:Port Peer Address:Port\n"
        "FIN-WAIT-2 0      0      10.0.0.10:48442    10.0.0.100:502\n"
        "TIME-WAIT  0      0      10.0.0.10:33222    10.0.0.110:502\n"
        "ESTAB      0      0      10.0.0.10:60292    10.0.0.214:502\n"
    )
    assert is_port_502_estab(sample, "10.0.0.100") is False
    assert is_port_502_estab(sample, "10.0.0.110") is False
    assert is_port_502_estab(sample, "10.0.0.214") is True


def test_evaluate_arm_pose_states_and_y_range():
    home_rad = [-0.354, -0.070, -0.383, 0.843, 2.107, 0.878, 0.728]
    home_deg = np.degrees(home_rad).tolist()

    at_home = evaluate_arm_pose("left", home_deg, home_rad, error_code=0, state=4, fk_y=-0.29, y_range=(-0.38, 1.0))
    assert at_home["status"] == "AT_CONFIG_HOME"
    assert at_home["ok"] is True and at_home["blocker"] is False

    # Close enough for home_arms.py (<= 90 deg)
    shifted = list(home_deg)
    shifted[4] += 40.0
    homeable = evaluate_arm_pose("left", shifted, home_rad, error_code=0, state=4, fk_y=-0.25, y_range=(-0.38, 1.0))
    assert homeable["status"] == "HOMEABLE"
    assert homeable["blocker"] is False

    # Beyond 90 deg requires manual move_joints.py
    far = list(home_deg)
    far[4] += 120.0
    manual = evaluate_arm_pose("left", far, home_rad, error_code=0, state=4)
    assert manual["status"] == "NEEDS_MANUAL_MOVE"
    assert manual["blocker"] is True

    # Controller error is always a blocker
    err = evaluate_arm_pose("left", home_deg, home_rad, error_code=22, state=4)
    assert err["status"] == "ERROR"
    assert err["blocker"] is True

    # At home_q but fk_y violates y_range -> not AT_CONFIG_HOME
    bad_y = evaluate_arm_pose("left", home_deg, home_rad, error_code=0, state=4, fk_y=-0.45, y_range=(-0.38, 1.0))
    assert bad_y["y_in_range"] is False
    assert bad_y["status"] != "AT_CONFIG_HOME"


@pytest.mark.parametrize(
    "name,expect_v4,expect_rot,expect_scaling",
    [
        ("teleop_real.yaml", False, False, None),
        ("teleop_same_15cm.yaml", False, False, 1.65),
        ("teleop_center.yaml", False, False, None),
        ("teleop_center_rot_v2.yaml", False, True, None),
        ("teleop_center_rot_v3.yaml", True, True, 1.65),
        ("teleop_wave.yaml", False, False, 1.65),
    ],
)
def test_summarize_repo_configs(name, expect_v4, expect_rot, expect_scaling):
    cfg = yaml.safe_load((REPO / "config" / name).read_text())
    s = summarize_config(cfg)
    assert s["uses_bridge_v4"] is expect_v4
    assert (not s["position_only"]) is expect_rot
    assert s["hand_scaling"] == expect_scaling
    line = format_limits_line(s)
    assert "radius" in line and "box" in line
    if expect_v4:
        assert "wrist 0.60 rad/s" in line
    if expect_scaling is None:
        assert any("hand.scaling" in w for w in s["warnings"])
