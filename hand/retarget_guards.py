"""
retarget_guards.py — the guard of hand/retarget_node_ego.py (see there), without ROS.

    guarded()      # patches the hand repo's VisionDexPilotRetargeter in place
"""
import numpy as np
from dexpilot_retarget import VisionDexPilotRetargeter

#: index of joint01 (the thumb's swing) in the solver's joints, and where it starts (rad)
THUMB_SWING, THUMB_START = 1, np.radians(-70.0)


def seeded_reset(retargeter) -> None:
    retargeter.model.reset()
    solver = retargeter.model.retargeting
    q = np.array(solver.last_qpos)
    q[THUMB_SWING] = THUMB_START
    solver.last_qpos = q


def guarded(cls=VisionDexPilotRetargeter) -> None:
    call, init = cls.__call__, cls.__init__

    def new_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        seeded_reset(self)

    def new_call(self, landmarks, metric=True):
        q = call(self, landmarks, metric=metric)
        if q[THUMB_SWING] > 0.0:
            seeded_reset(self)
            q = call(self, landmarks, metric=metric)
        return q

    cls.__init__ = new_init
    cls.reset = seeded_reset
    cls.__call__ = new_call
