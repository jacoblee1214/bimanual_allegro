"""arm/xarm_bridge_node_v4.py: a step is scaled as a whole until every joint is within its own cap."""
import numpy as np
import pytest

pytest.importorskip("xarm")
from arm.xarm_bridge_node_v4 import limited_step  # noqa: E402

CAPS = np.array([0.003, 0.003, 0.003, 0.003, 0.006, 0.006, 0.006])   # 0.3 and 0.6 rad/s at 100 Hz


def test_small_step_passes_unchanged():
    step = np.array([0.001, -0.002, 0.0, 0.003, 0.005, -0.006, 0.004])
    out, clipped = limited_step(step, CAPS)
    assert not clipped and np.array_equal(out, step)


def test_wrist_may_go_faster_than_the_rest():
    out, clipped = limited_step(np.array([0.0, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0]), CAPS)
    assert clipped and out[4] == pytest.approx(0.006)


def test_large_step_is_scaled_as_a_whole_and_no_joint_exceeds_its_cap():
    step = np.array([0.03, -0.01, 0.0, 0.02, 0.05, -0.04, 0.01])
    out, clipped = limited_step(step, CAPS)
    assert clipped and (np.abs(out) <= CAPS + 1e-12).all()
    assert np.allclose(out / np.linalg.norm(out), step / np.linalg.norm(step))     # same direction
