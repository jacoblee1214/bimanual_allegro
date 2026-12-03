# 14. Telling left from right

2026-12-03. The ego tracker names the hands by where they are in the picture
(vision/handedness_ego.py), chosen in M3 (docs/results/m3_ego_labels.md) when MediaPipe's own
label was right only 70 to 82 % of the time. The user's objection: it should come from the
hand itself. Position fails when a hand crosses the middle, when the arms cross, and for one
hand alone on the other half of the picture.

## The label, measured again

With the hands never crossing, the picture's half is the truth:

| clip | label right, per phase | highest score of a wrong label | two hands with the same label |
|---|---|---|---|
| ego_turns2 (camera looking down at the hands) | 96 to 100 % | 0.98 | 56 of 1426 frames |
| ego_turns (hands on the bottom edge) | 87 to 100 % | 1.00 | 99 of 1234 frames |

Much better than in M3, and still wrong about once a second with a high score: the label
alone would make the robot's hands change sides.

## Label + tracking

`vision/handedness_track.py` (TrackedSides): a hand that appears is named by its label; after
that each side follows the detection nearest to where it was; a lone detection where both
sides last were goes by its label; and when at least 15 of a side's recent labels are known
and over 80 % of them disagree with its name, the names are swapped.

## Clip ego_cross (tools/record_ego_cross.py, tools/eval_left_right.py)

The camera was somewhere else again for this clip: above and behind the operator's right
shoulder, with the head in the picture and the hands 0.78 to 0.87 m away. At the start the
head hides the right hand (two hands in 45 of 117 and 34 of 150 frames of the first two
phases). In r_over, l_over and r_only the scripted motion was not done as written (both hands
stay in view in r_only), so only these phases separate the rules:

| phase | rule | left hand carries the other label | right | jumps of a side over 0.15 of the width |
|---|---|---|---|---|
| ready (one hand, near the middle) | position | 0 % | 57 % | 1 |
| | tracked | 0 % | 7 % | 0 |
| cross (arms crossed three times) | position | 37 % | 48 % | 0 |
| | label per frame | 0 % | 11 % | 0 |
| | tracked | 0 % | 11 % | 0 |
| together | label per frame | 7 % | 20 % | 20 |
| | tracked | 8 % | 21 % | 0 |
| l_only (left hand alone) | position | 9 % | (none published) | 0 |
| | tracked | 4 % | 25 frames published as right | 0 |

- Crossed arms: the position rule names both hands wrongly while they are crossed; the tracked
  rule keeps them. The contact sheet of the cross phase (24 frames) shows the tracked names on
  the correct hands in every frame looked at.
- Hands together: the label alone changes a side's hand 20 times; tracked, never.
- One hand near the middle at the start: position calls the left hand "right" 57 % of the time.
- Weakness of the tracked rule: a hand that appears with a wrong label keeps the wrong name
  until 15 labels have been seen (0.5 s): 25 frames of the left hand published as right in
  l_only.
- ego_turns2 (no crossing): the two rules give the same names on every frame.

## Use

`demo/demo_tracker_node_v4.py`, `vision/hand_tracker_ego_v4.py`;
`tools/run_teleop_real_v2.sh ... --sides tracked` (default: position). Replayed through the
node on ego_cross (tracker only, ROS domain 77): runs to the end. Not run live, and not with
the arms.

Open: the right hand's labels are poor in this clip (10 to 38 % wrong in some phases, behind
the head and far away); with the camera where ego_turns2 had it they were 96 to 100 % right.
A clip with crossings from that camera position is still missing.
