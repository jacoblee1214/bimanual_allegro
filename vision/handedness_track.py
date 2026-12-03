"""
handedness_track.py — left/right from the hand itself, kept by tracking.

vision/handedness_ego.py names hands by where they are in the picture, which fails when a
hand crosses the middle or the arms cross. MediaPipe's own label looks at the hand, but it
is wrong on a few percent of the frames with a high score (docs/14_left_right.md), so a hand
named by its label alone would change sides about once a second. Here:

  1. a hand that appears is named by its label (two at once with the same label: the higher
     score keeps it, the other takes the side that is left);
  2. after that each side follows the detection nearest to where it was (both sides at once:
     the pairing with the smaller total distance), whatever that frame's label says;
  3. a lone detection near where both sides last were is given to the side its label names;
  4. the labels of the last `votes` frames are kept per side; once a side has `min_votes`
     of them and more than `swap_share` disagree with its name, the names are swapped
     (or, with one side alive, that side is renamed).

Positions are image positions (x, y over width and height) of the palm's middle.
"""
from __future__ import annotations

from collections import deque
from typing import NamedTuple, Optional, Sequence

import numpy as np

SIDES = ("left", "right")


class Hand(NamedTuple):
    side: str           # the detector's label as a side: "left" or "right"
    score: float
    xy: tuple[float, float]


def other(side: str) -> str:
    return "right" if side == "left" else "left"


class TrackedSides:
    def __init__(self, memory_s: float = 0.5, near: float = 0.12, votes: int = 30, min_votes: int = 15,
                 swap_share: float = 0.8) -> None:
        self.memory_s, self.near, self.votes, self.swap_share = memory_s, near, votes, swap_share
        self.min_votes = min_votes
        self._last: dict[str, tuple[float, np.ndarray]] = {}
        self._votes: dict[str, deque] = {s: deque(maxlen=votes) for s in SIDES}
        self.swaps = 0

    def reset(self) -> None:
        self._last.clear()
        for v in self._votes.values():
            v.clear()

    def _alive(self, t: float) -> dict[str, np.ndarray]:
        return {s: p for s, (lt, p) in self._last.items() if t - lt <= self.memory_s}

    def __call__(self, hands: Sequence[Hand], t: float) -> dict[str, int]:
        """{"left": i, "right": j} into `hands` (the first two are used)."""
        hands = list(hands)[:2]
        alive = self._alive(t)
        for s in SIDES:                                 # a side not seen for a while starts afresh
            if s not in alive:
                self._votes[s].clear()
        if not hands:
            return {}
        xy = [np.asarray(h.xy, dtype=np.float64) for h in hands]
        if len(hands) == 2:
            if len(alive) == 2:
                keep = np.linalg.norm(alive["left"] - xy[0]) + np.linalg.norm(alive["right"] - xy[1])
                swap = np.linalg.norm(alive["left"] - xy[1]) + np.linalg.norm(alive["right"] - xy[0])
                sides = {"left": 0, "right": 1} if keep <= swap else {"left": 1, "right": 0}
            elif len(alive) == 1:
                s = next(iter(alive))
                i = int(np.argmin([np.linalg.norm(alive[s] - p) for p in xy]))
                sides = {s: i, other(s): 1 - i}
            elif hands[0].side != hands[1].side:
                sides = {hands[0].side: 0, hands[1].side: 1}
            else:
                i = int(np.argmax([h.score for h in hands]))
                sides = {hands[i].side: i, other(hands[i].side): 1 - i}
        else:
            d = {s: float(np.linalg.norm(p - xy[0])) for s, p in alive.items()}
            if len(d) == 2 and max(d.values()) <= self.near:        # both were here: the hand says which
                sides = {hands[0].side: 0}
            elif d and min(d.values()) <= self.near:
                sides = {min(d, key=d.get): 0}
            elif len(d) == 1 and next(iter(d)) == hands[0].side:    # far from the only side alive, same label:
                sides = {hands[0].side: 0}                          # that side's hand has moved fast
            else:
                sides = {hands[0].side: 0}
        for s, i in sides.items():
            self._last[s] = (t, xy[i])
            self._votes[s].append(hands[i].side == s)
        self._correct(sides)
        return sides

    def _correct(self, sides: dict[str, int]) -> None:
        wrong = {s: 1.0 - float(np.mean(v)) for s, v in self._votes.items() if len(v) >= self.min_votes}
        if not wrong or min(wrong.values()) <= self.swap_share:
            return
        if len(wrong) == 1 and len(sides) == 2:         # the other side has not been seen long enough yet
            return
        self._last = {other(s): v for s, v in self._last.items()}
        for v in self._votes.values():
            v.clear()
        renamed = {other(s): i for s, i in sides.items()}
        sides.clear()
        sides.update(renamed)
        self.swaps += 1


def palm_xy(image_landmarks: np.ndarray) -> tuple[float, float]:
    """The middle of the wrist and the four knuckles, in image coordinates."""
    p = np.asarray(image_landmarks, dtype=np.float64).reshape(21, 3)[[0, 5, 9, 13, 17], :2].mean(0)
    return float(p[0]), float(p[1])
