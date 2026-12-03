"""vision/handedness_track.py: names from the labels, kept by tracking, corrected by the labels' majority."""
from vision.handedness_track import Hand, TrackedSides


def run(tracker, frames, dt=1 / 30):
    return [tracker(hands, i * dt) for i, hands in enumerate(frames)]


def test_names_follow_the_hands_across_a_crossing():
    # left starts at x 0.2 and goes to 0.8, right the other way; labels always right
    frames = [[Hand("left", 0.9, (0.2 + 0.6 * i / 60, 0.5)), Hand("right", 0.9, (0.8 - 0.6 * i / 60, 0.6))] for i in range(61)]
    out = run(TrackedSides(), frames)
    assert all(o == {"left": 0, "right": 1} for o in out)


def test_wrong_labels_for_a_few_frames_change_nothing():
    frames = [[Hand("left", 0.9, (0.2, 0.5)), Hand("right", 0.9, (0.8, 0.5))] for _ in range(20)]
    frames += [[Hand("right", 0.95, (0.2, 0.5)), Hand("right", 0.9, (0.8, 0.5))] for _ in range(5)]
    frames += [[Hand("right", 0.95, (0.2, 0.5)), Hand("left", 0.9, (0.8, 0.5))] for _ in range(5)]
    assert all(o == {"left": 0, "right": 1} for o in run(TrackedSides(), frames))


def test_a_wrong_start_is_corrected_by_the_majority():
    frames = [[Hand("right", 0.9, (0.2, 0.5)), Hand("left", 0.6, (0.8, 0.5))]]          # one bad first frame
    frames += [[Hand("left", 0.9, (0.2, 0.5)), Hand("right", 0.9, (0.8, 0.5))] for _ in range(60)]
    tracker = TrackedSides()
    out = run(tracker, frames)
    assert out[0] == {"right": 0, "left": 1} and out[-1] == {"left": 0, "right": 1} and tracker.swaps == 1


def test_one_hand_across_the_middle_keeps_its_name():
    frames = [[Hand("left", 0.9, (0.2 + 0.6 * i / 60, 0.5))] for i in range(61)]
    assert all(o == {"left": 0} for o in run(TrackedSides(), frames))


def test_a_side_not_seen_for_a_while_is_named_afresh():
    tracker = TrackedSides()
    assert tracker([Hand("left", 0.9, (0.3, 0.5))], 0.0) == {"left": 0}
    assert tracker([Hand("right", 0.9, (0.3, 0.5))], 2.0) == {"right": 0}
