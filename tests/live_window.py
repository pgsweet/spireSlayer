"""Run explicitly with python -m tests.live_window on a visible Windows desktop."""

import ctypes
import os
import time
import tkinter as tk

import mss
import win32gui
from PIL import Image, ImageChops

from src.capture import ScreenCapture


def main():
    # Match the capture backend's DPI awareness before creating the test window.
    with mss.MSS():
        root = tk.Tk()
    try:
        title = f"Spire Slayer capture test {os.getpid()}"
        root.title(title)
        root.attributes("-topmost", True)
        root.update()
        hwnd = win32gui.FindWindow(None, title)
        # Keep the test pattern rectangular even at Windows 11's rounded corners.
        corner_preference = ctypes.c_int(1)  # DWMWCP_DONOTROUND
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            ctypes.c_void_p(hwnd), 33, ctypes.byref(corner_preference),
            ctypes.sizeof(corner_preference)
        )
        canvas = tk.Canvas(root, borderwidth=0, highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        capture = ScreenCapture(window_title=title)
        for width, height, x, y in [(320, 200, 80, 90), (401, 251, 160, 120)]:
            root.geometry(f"{width}x{height}+{x}+{y}")
            canvas.delete("all")
            expected = Image.new("RGB", (width, height), "#2070a0")
            canvas.configure(background="#2070a0")
            box = (5, 8, 41, 75)
            canvas.create_rectangle(*box, fill="#fc8040", outline="")
            expected.paste("#fc8040", box)
            root.update()
            deadline = time.monotonic() + 90
            print(f"Focus {title} to test the foreground capture.", flush=True)
            while win32gui.GetForegroundWindow() != hwnd:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Test window never got focus.")
                root.update()
                time.sleep(0.05)
            time.sleep(0.4)
            root.update()
            frame = capture.capture()
            origin = (canvas.winfo_rootx(), canvas.winfo_rooty())
            if frame.screen_point(0, 0) != origin:
                raise AssertionError(f"Client origin {origin}, captured {frame.origin}")
            actual = frame.to_image()
            if actual.size != expected.size:
                raise AssertionError(f"Client {expected.size}, captured {actual.size}")
            mismatch = ImageChops.difference(actual, expected).getbbox()
            if mismatch:
                raise AssertionError(f"Unexpected client pixels in {mismatch}")
            print(f"Matched all pixels at {width}x{height} near ({x}, {y})")
    finally:
        root.destroy()


if __name__ == "__main__":
    main()
