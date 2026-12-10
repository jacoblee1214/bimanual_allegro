#!/usr/bin/env python3
"""
place_window.py — put a window at a place on the screen (X11), once it appears.

The window manager ignores the position RViz asks for at start, and no window tool (wmctrl,
xdotool) is installed; this asks through Xlib directly. launch/teleop_real_v2.launch.py uses it
to put RViz on the right half of the screen beside the camera picture (big:=true).

Usage:
    tools/place_window.py "RViz" 1280 0 1280 1600      # title part, x, y, width, height
"""
import ctypes
import ctypes.util
import subprocess
import sys
import time


def window_id(title: str) -> int | None:
    """The outermost client window whose title contains `title` (xwininfo lists frames first)."""
    tree = subprocess.run(["xwininfo", "-root", "-tree"], capture_output=True, text=True).stdout
    for line in tree.splitlines():
        if f'{title}"' in line and "mutter-x11-frames" not in line:
            return int(line.split()[0], 16)
    return None


def main() -> None:
    title, x, y, w, h = sys.argv[1], *(int(v) for v in sys.argv[2:6])
    x11 = ctypes.CDLL(ctypes.util.find_library("X11"))
    x11.XOpenDisplay.restype = ctypes.c_void_p
    display = ctypes.c_void_p(x11.XOpenDisplay(None))
    end = time.monotonic() + 60.0
    while time.monotonic() < end:
        wid = window_id(title)
        if wid is not None:
            time.sleep(1.0)                                   # let the window manager finish mapping it
            for _ in range(3):                                # it may place the window once more itself
                x11.XMoveResizeWindow(display, ctypes.c_ulong(wid), x, y, w, h)
                x11.XFlush(display)
                time.sleep(0.7)
            return
        time.sleep(0.5)
    sys.exit(f"no window with '{title}' in its title within 60 s")


if __name__ == "__main__":
    main()
