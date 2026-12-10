"""step_limit.py — one joint step kept within per-joint caps (arm/xarm_bridge_node_v4.py)."""
import numpy as np


def limited_step(step: np.ndarray, max_step: np.ndarray) -> tuple[np.ndarray, bool]:
    """`step` scaled down as a whole until no joint exceeds its `max_step`; and whether it was."""
    ratio = float((np.abs(step) / max_step).max())
    return (step / ratio, True) if ratio > 1.0 else (step, False)
