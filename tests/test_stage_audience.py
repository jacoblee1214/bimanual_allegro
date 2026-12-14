"""Exercise staging with synthetic encoder feedback. No controller connection."""
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

try:
    from tools import stage_audience as stage
except ImportError:
    stage = None

pytestmark = pytest.mark.skipif(stage is None, reason="requires arm environment")


@pytest.fixture
def hardware(monkeypatch, tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    for name in ("teleop_audience.yaml", "teleop_same_15cm.yaml"):
        (config / name).write_bytes((stage.ROOT / "config" / name).read_bytes())
    (config / "robots.local.yaml").write_text("xarm: {left: left, right: right}")
    home = yaml.safe_load((config / "teleop_same_15cm.yaml").read_text())["home_q"]
    q = {side: np.degrees(row) for side, row in home.items()}
    monkeypatch.setattr(stage, "ROOT", tmp_path)
    monkeypatch.setattr(stage, "read_joints", lambda side: q[side])
    monkeypatch.setattr(stage, "require_free_arms", lambda: None)
    move = Mock()
    monkeypatch.setattr(stage.subprocess, "run", move)
    return q, move


def test_unknown_second_arm_blocks_first_move(hardware):
    q, move = hardware
    q["right"] += 15.0
    with pytest.raises(SystemExit, match="right is outside"):
        stage.main()
    move.assert_not_called()


def test_decline_at_first_arm(hardware, monkeypatch):
    _, move = hardware
    monkeypatch.setattr("builtins.input", lambda _: "")
    with pytest.raises(SystemExit, match="cancelled"):
        stage.main()
    move.assert_not_called()


def test_encoder_must_confirm_arrival_before_next_arm(hardware, monkeypatch):
    _, move = hardware
    monkeypatch.setattr("builtins.input", lambda _: "raise left")
    with pytest.raises(SystemExit, match="left did not reach"):
        stage.main()
    assert move.call_count == 1


def test_both_arrivals(hardware, monkeypatch):
    q, move = hardware
    def apply(cmd, check):
        side = cmd[cmd.index("--side") + 1]
        start = cmd.index("--target") + 1
        q[side] = np.array(cmd[start:start + 7], float)
    move.side_effect = apply
    answers = iter(("raise left", "raise right"))
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    stage.main()
    stage.main()  # already staged, no more commands
    assert move.call_count == 2
