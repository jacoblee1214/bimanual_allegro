"""Check standalone HOME and the HOME step shared by both following modes."""
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import return_show_home as home
except ImportError:
    home = None

pytestmark = pytest.mark.skipif(home is None, reason="requires arm environment")


@pytest.fixture
def robot(tmp_path, monkeypatch):
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "robots.local.yaml").write_text("xarm: {left: left, right: right}")
    (cfg / "show_follow.yaml").write_text(yaml.safe_dump({"home_q": {s: [0.] * 7 for s in ("left", "right")}}))
    q = {s: np.ones(7) * 12 for s in ("left", "right")}
    monkeypatch.setattr(home, "ROOT", tmp_path)
    monkeypatch.setattr(home, "read_joints", lambda side: q[side])
    monkeypatch.setattr(home, "require_free_arms", lambda: None)
    move = Mock()
    monkeypatch.setattr(home.subprocess, "run", move)
    monkeypatch.setattr("builtins.input", lambda _: "home")
    return q, move


def test_checks_both_before_moving(robot):
    q, move = robot
    q["right"][1] = 91
    with pytest.raises(SystemExit, match="90"):
        home.main()
    move.assert_not_called()


def test_arrival_failure_stops_sequence(robot):
    _, move = robot
    with pytest.raises(SystemExit, match="도착"):
        home.main()
    assert move.call_count == 1


def test_returns_and_skips_when_already_home(robot):
    q, move = robot
    def go(cmd, check):
        assert check and cmd[cmd.index("--speed") + 1] == "5"
        q[cmd[cmd.index("--side") + 1]][:] = 0.
    move.side_effect = go
    home.main()
    home.main()
    assert move.call_count == 2
