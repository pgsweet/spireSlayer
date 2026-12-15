from dataclasses import dataclass
from time import monotonic_ns

import mss
import numpy as np
from PIL import Image

from .frame import Frame
from .window import WindowNotFoundError, find_window


@dataclass
class ScreenCapture:
    monitor_index: int = 1
    window_title: str | None = None

    def capture(self) -> Frame:
        """Grab once, keeping the geometry that belongs to those pixels."""
        # MSS sets per-monitor DPI awareness on Windows before we measure.
        with mss.MSS() as desktop:
            monitors = desktop.monitors
            window = None
            if self.window_title is not None:
                if not self.window_title.strip():
                    raise ValueError("Window title cannot be empty.")
                window = find_window(self.window_title)
                region = window.capture_box(monitors[1:])
            else:
                if not 0 <= self.monitor_index < len(monitors):
                    raise ValueError(f"Monitor index {self.monitor_index} is not available.")
                region = monitors[self.monitor_index]

            timestamp = monotonic_ns()
            shot = desktop.grab(region)
            if window is not None and find_window(self.window_title) != window:
                raise WindowNotFoundError("Window changed during capture. Try again.")
            pixels = np.asarray(shot)[:, :, :3].copy()
            return Frame(pixels, (shot.left, shot.top), window, timestamp)

    def get_image(self) -> Image.Image:
        """Take a new screenshot and return a Pillow RGB image."""
        return self.capture().to_image()

    def get_frame(self) -> np.ndarray:
        """Take a new screenshot and return an OpenCV-style BGR array."""
        return self.capture().bgr
