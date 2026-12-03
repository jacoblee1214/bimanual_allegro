"""
spoken_phases.py — run tools/record_ego_depth.py with other phases, each announced aloud.

With the camera above and behind the head the operator cannot watch the laptop, and the
phases were forgotten or done differently (docs/13_wrist_rotation.md, docs/14_left_right.md).
record_ego_depth.py draws the phase's text on its preview every frame; here its cv2 is
wrapped so that a new text is also spoken once (spd-say, Korean), without changing that file.

    run(PHASES, SPEECH, default_name)     PHASES as in record_ego_depth.py: (name, seconds, text on screen)
                                          SPEECH: {name: what to say}
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_ego_depth as base  # noqa: E402


def say(text: str) -> None:
    try:
        subprocess.Popen(["spd-say", "-l", "ko", "-r", "-10", text])
    except OSError:
        pass                                    # no speech tool: the screen text is still there


class SpeakingCv2:
    """record_ego_depth's cv2, with putText also speaking each phase's text when it first appears."""

    def __init__(self, cv2, speech_by_text: dict[str, str]) -> None:
        self._cv2, self._speech, self._said = cv2, speech_by_text, None

    def __getattr__(self, name):
        return getattr(self._cv2, name)

    def putText(self, image, text, *args, **kwargs):
        key = text.split("  (")[0]
        if key != self._said and key in self._speech:
            self._said = key
            say(self._speech[key])
        return self._cv2.putText(image, text, *args, **kwargs)


def run(phases, speech: dict[str, str], default_name: str, doc: str) -> None:
    base.PHASES = phases
    base.__doc__ = doc
    base.cv2 = SpeakingCv2(base.cv2, {text: speech[name] for name, _, text in phases})
    if "--name" not in sys.argv:
        sys.argv += ["--name", default_name]
    base.main()
    say("녹화 끝났습니다")
