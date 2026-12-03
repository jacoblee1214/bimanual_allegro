"""
hand_tracker_ego_v4.py — the depth ego tracker (v3) with left and right from the hand itself.

DepthEgoHandTracker names the hands by where they are in the picture (vision/handedness_ego.py).
TrackedDepthEgoHandTracker names them by MediaPipe's label when they appear and keeps the
names by tracking (vision/handedness_track.py, docs/14_left_right.md), so a hand may cross the
middle and the arms may cross. Everything else is v3's.
"""
from __future__ import annotations

from vision.hand_tracker_ego_v3 import DepthEgoHandTracker
from vision.handedness_track import Hand, TrackedSides, palm_xy


class TrackedDepthEgoHandTracker(DepthEgoHandTracker):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._tracked, self._raw = TrackedSides(), []
        self.sides = self._name

    def detect(self, frame_bgr, t):
        self._raw = super().detect(frame_bgr, t)
        return self._raw

    def _name(self, detections, t: float) -> dict[str, int]:
        # `detections` are v3's (label, score, wrist x) of self._raw, in the same order
        to_side = self.label_to_side
        hands = [Hand(to_side[r.label], r.score, palm_xy(r.image_landmarks)) for r in self._raw if r.label in to_side]
        if len(hands) != len(self._raw):
            return {}
        return self._tracked(hands, t)
