#!/usr/bin/env python3
"""
record_hand_video.py — keep what the hand camera saw during a run, next to its record.csv.

The tracker publishes every camera frame on /camera/image_raw. This writes them, at most
--fps a second and --width wide, to <run>/hand.mp4, and the time of each frame to
<run>/hand_frames.csv (frame number, CLOCK_MONOTONIC seconds). record_run_v3.py writes its own
start on the same clock to record.log ("t0_monotonic ..."), so a record.csv time t is video frame
time t0 + t: tools/hand_video_at.py cuts out the pictures of a moment.

Why: on 2026-12-10 the right hand of show_wrist_real_..._190706 did not follow in any version of
the retargeting, from landmarks alone there was no telling why, and nothing of the picture was kept.

Usage (with .venv-vision; tools/run_teleop_real_v6.sh starts it):
    tools/record_hand_video.py --out data/runs/<tag>
"""
import argparse
import signal
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fps", type=float, default=15.0)
    p.add_argument("--width", type=int, default=640)
    args = p.parse_args()

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("record_hand_video")
    state = {"writer": None, "n": 0, "last": 0.0}
    times = open(args.out / "hand_frames.csv", "w")
    times.write("frame,t_monotonic\n")

    def on_image(m: Image) -> None:
        now = time.monotonic()
        if now - state["last"] < 1.0 / args.fps or m.encoding not in ("bgr8", "rgb8"):
            return
        frame = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        if m.encoding == "rgb8":
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        if m.width != args.width:
            frame = cv2.resize(frame, (args.width, round(m.height * args.width / m.width)))
        if state["writer"] is None:
            h, w = frame.shape[:2]
            state["writer"] = cv2.VideoWriter(str(args.out / "hand.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                              args.fps, (w, h))
        state["writer"].write(frame)
        times.write(f"{state['n']},{now:.4f}\n")
        state["n"] += 1
        state["last"] = now

    node.create_subscription(Image, "/camera/image_raw", on_image,
                             QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT))
    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.append(True))
    while not stop:
        rclpy.spin_once(node, timeout_sec=0.05)
    if state["writer"] is not None:
        state["writer"].release()
    times.close()
    print(f"{state['n']} frames -> {args.out / 'hand.mp4'}")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
