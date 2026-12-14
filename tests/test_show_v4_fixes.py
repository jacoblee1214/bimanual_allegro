"""Unit tests for v4/v6 show stabilization fixes (URDF clamping, libmodbus recovery, panel v4)."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from hand.hand_bridge_node_v2 import CONTROLLER_JOINT_ORDER, clamp_and_step, load_urdf_joint_limits
from tools.preflight_real_v3 import evaluate_hand_health_v3
from tools.return_show_home_v3 import target_home_deg
from tools.stage_audience_v2 import is_safe_idle_state

REPO = Path(__file__).resolve().parents[1]
HAND_REPO = Path(os.environ.get("ALLEGRO_TELEOP_DIR", Path.home() / "allegro_vision_teleop"))

try:
    from show import demo_panel_v4 as panel
except ImportError:
    panel = None


def test_urdf_joint_limits_match_hardware_verified_left_abduction():
    if not (HAND_REPO / "urdf" / "allegro_hand_v6_left.urdf").is_file():
        pytest.skip("hand repo URDF absent")
    lo_l, hi_l = load_urdf_joint_limits(HAND_REPO, "left")
    lo_r, hi_r = load_urdf_joint_limits(HAND_REPO, "right")
    idx = {name: i for i, name in enumerate(CONTROLLER_JOINT_ORDER)}
    # Verified 2026-10-08 hardware abduction signs on left hand match right hand signs
    assert lo_l[idx["joint10"]] == pytest.approx(-0.384, abs=0.01)
    assert hi_l[idx["joint10"]] == pytest.approx(1.309, abs=0.01)
    assert lo_l[idx["joint30"]] == pytest.approx(-1.309, abs=0.01)
    assert hi_l[idx["joint30"]] == pytest.approx(0.384, abs=0.01)
    assert lo_l[idx["joint40"]] == pytest.approx(-1.309, abs=0.01)
    assert hi_l[idx["joint40"]] == pytest.approx(0.436, abs=0.01)
    assert hi_r[idx["joint11"]] == pytest.approx(1.571, abs=0.01)
    # Four-finger flexion joints (joint{1..4}{1..3}) must never command < 0.0 rad backward hyper-extension
    for lo in (lo_l, lo_r):
        for f in range(1, 5):
            for j in range(1, 4):
                assert lo[idx[f"joint{f}{j}"]] >= 0.0


def test_clamp_and_step_prevents_out_of_limit_startup_commands():
    lo = np.full(20, -0.07)
    hi = np.full(20, 1.571)
    # Simulate relaxed hanging finger at 1.89 rad (> 1.571)
    q_sent = np.clip(np.full(20, 1.89), lo, hi)
    q_target = np.full(20, 2.00)
    out = clamp_and_step(q_sent, q_target, max_step=0.03, lo=lo, hi=hi)
    assert (out >= lo - 1e-12).all() and (out <= hi + 1e-12).all()
    # Moving back toward 0.0 respects speed cap
    out2 = clamp_and_step(out, np.zeros(20), max_step=0.03, lo=lo, hi=hi)
    assert np.allclose(out - out2, 0.03)


def test_modbus_recovery_library_exports_hook():
    so = REPO / "hand" / "libmodbus_recovery.so"
    assert so.is_file(), "hand/libmodbus_recovery.so not compiled"
    out = subprocess.check_output(["nm", "-D", str(so)], text=True)
    assert "modbus_set_response_timeout" in out


def test_run_teleop_real_v6_wires_v3_home_preflight_and_v4_launch():
    text = (REPO / "tools" / "run_teleop_real_v6.sh").read_text()
    assert "tools/return_show_home_v3.py" in text
    assert "tools/return_show_home.py" not in text
    assert "tools/preflight_real_v3.py" in text
    assert "tools/relax_hands.py" in text
    assert "launch/teleop_real_v4.launch.py" in text
    assert "libmodbus_recovery.so" in text
    assert 'if [ "$DURATION" != "0" ]; then' in text

    panel_sh = (REPO / "tools" / "run_demo_panel_v4.sh").read_text()
    assert "--duration 0" in panel_sh
    assert "config/show_${profile}_v2.yaml" in panel_sh

    launch_py = (REPO / "launch" / "teleop_real_v4.launch.py").read_text()
    assert "RETARGET_NODE', 'ego_v5'" in launch_py   # v5 = v4 + the pinch refinement on the right hand
    assert "hand_bridge_node_v2.py" in launch_py
    assert "if not bridges and float(arg[\"duration\"]) > 0:" in launch_py


def test_show_v2_configs_have_snappy_hand_tuning():
    import yaml

    for name in ("show_audience_v2.yaml", "show_follow_v2.yaml", "show_wrist_v2.yaml"):
        cfg = yaml.safe_load((REPO / "config" / name).read_text())
        assert cfg["hand"]["max_joint_speed"] >= 5.0
        assert cfg["hand"]["scaling"] == 1.65
        assert cfg["hand"]["output_alpha"] >= 0.45


def test_preflight_v3_allows_cool_idle_latched_overload_only():
    # FW 0x0103 latched 0x0001 while torque is OFF and cool (40 C) -> warn, do not block
    idle_ovl = evaluate_hand_health_v3("left", 0x0103, 0, 0x0001, [40] * 20, [0.0] * 20, torque_enabled=False)
    assert idle_ovl["ok"] is True
    assert len(idle_ovl["warnings"]) == 1

    # Active overload with torque ON -> must block
    active_ovl = evaluate_hand_health_v3("left", 0x0103, 0, 0x0001, [40] * 20, [0.0] * 20, torque_enabled=True)
    assert active_ovl["ok"] is False

    # Hot overload even with torque OFF -> must block
    hot_ovl = evaluate_hand_health_v3("left", 0x0103, 0, 0x0001, [56] * 20, [0.0] * 20, torque_enabled=False)
    assert hot_ovl["ok"] is False

    # Other hardware faults (e.g. Overheat 0x0004 or FingerFault 0x0200) -> always block
    fault = evaluate_hand_health_v3("left", 0x0103, 0, 0x0005, [40] * 20, [0.0] * 20, torque_enabled=False)
    assert fault["ok"] is False


def test_return_show_home_v3_supports_both_audience_and_follow_configs():
    follow = target_home_deg(REPO / "config" / "show_follow.yaml")
    audience = target_home_deg(REPO / "config" / "show_audience.yaml")
    # Audience pose raises wrist pitch (joint6) ~80 deg so palms face the audience
    assert audience["left"][5] - follow["left"][5] > 70.0
    assert audience["right"][5] - follow["right"][5] > 70.0
    # Max per-joint delta between follow HOME and audience pose stays under 90 deg safety cap
    for side in ("left", "right"):
        assert np.max(np.abs(audience[side] - follow[side])) < 90.0


def test_stage_audience_v2_accepts_clean_stop_state_4():
    assert is_safe_idle_state(0, 0, 0, [0, 0], 0) is True
    assert is_safe_idle_state(0, 0, 0, [0, 0], 2) is True
    # Clean stop left by xarm_bridge on exit (state=4, faults=[0, 0]) must be accepted
    assert is_safe_idle_state(0, 0, 0, [0, 0], 4) is True
    # Busy (1), paused (3), error state (5), or nonzero fault code must be rejected
    assert is_safe_idle_state(0, 0, 0, [0, 0], 1) is False
    assert is_safe_idle_state(0, 0, 0, [0, 0], 5) is False
    assert is_safe_idle_state(0, 0, 0, [22, 0], 4) is False


@pytest.mark.skipif(panel is None, reason="requires ROS and PyQt")
@pytest.mark.parametrize(
    "profile,pose_select,tokens",
    [
        ("audience", "audience", ["raise left", "raise right", "yes"]),
        ("wrist", "wrist", ["release hands", "home", "yes"]),
        ("home", "wrist", ["home"]),
        ("home_audience", "audience", ["home"]),
    ],
)
def test_panel_v4_buttons_send_one_current_approval(profile, pose_select, tokens, monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = panel.W.QApplication.instance() or panel.W.QApplication([])
    window = panel.Console()
    window.show()
    # Panel exposes only the two requested show modes: audience and 45-deg wrist follow
    assert [window.pose.itemData(i) for i in range(window.pose.count())] == ["audience", "wrist"]
    seen = tmp_path / "responses"
    fake = tmp_path / "prompt.py"
    fake.write_text(
        """import sys
for token in sys.argv[2:]:
    reply = input(f"Type '{token}' to move: ")
    with open(sys.argv[1], "a") as out: print(reply, file=out)
    if reply != token: sys.exit(2)
"""
    )
    spawn = panel.subprocess.Popen

    def rehearsal(command, **kwargs):
        assert Path(command[0]).name == "run_demo_panel_v4.sh"
        assert command[1:] == [profile, "real"]
        return spawn([sys.executable, str(fake), str(seen), *tokens], **kwargs)

    monkeypatch.setattr(panel.subprocess, "Popen", rehearsal)
    init = panel.rclpy.init
    monkeypatch.setattr(panel.rclpy, "init", lambda **kw: init(context=kw["context"], domain_id=96))
    window.mode.setCurrentIndex(window.mode.findData("real"))
    window.pose.setCurrentIndex(window.pose.findData(pose_select))
    if profile not in ("home", "home_audience"):
        window.start.click()
    else:
        if profile == "home_audience":
            assert window.home.text() == "관객 초기 자세로 이동"
        else:
            assert window.home.text() == "양팔 초기 자세 복귀"
        window.home.click()

    def wait(predicate):
        limit = time.monotonic() + 5
        while not predicate():
            app.processEvents()
            time.sleep(0.01)
            assert time.monotonic() < limit

    try:
        for token in tokens:
            wait(lambda: window.pending == token and window.submit.isEnabled())
            window.submit.click()
            assert not window.submit.isEnabled()
        wait(lambda: window.proc is None)
        assert seen.read_text().splitlines() == tokens
        assert window.home.isEnabled()
    finally:
        window.close()
