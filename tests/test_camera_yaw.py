"""tools/calibrate_camera_yaw.py: the push direction gives the camera's yaw."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
pytest.importorskip("pyrealsense2")
from calibrate_camera_yaw import yaw_from_push  # noqa: E402
from measure_camera_tilt import mapping_from_up, turned  # noqa: E402


@pytest.mark.parametrize("yaw", [0.0, 60.0, 135.0, 180.0, -90.0])
@pytest.mark.parametrize("pitch", [10.0, 40.0, 55.0])
def test_push_forward_recovers_yaw(yaw, pitch):
    a = np.radians(pitch)
    up = np.array([0.0, -np.cos(a), -np.sin(a)])                    # camera pitched down
    R_cb = turned(mapping_from_up(up), yaw)                           # camera -> robot, for this yaw
    push_cam = R_cb.T @ np.array([0.2, 0.0, 0.03])                    # 20 cm forward, 3 cm up, as the camera sees it
    start = np.array([0.1, 0.0, 0.8])
    got, length, vertical = yaw_from_push(start, start + push_cam, up)
    assert abs((got - yaw + 180) % 360 - 180) < 1e-6
    assert length == pytest.approx(0.2) and vertical == pytest.approx(0.03)
