from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic_ns
from uuid import uuid4

import numpy as np
from PIL import Image

from .window import Window


@dataclass(frozen=True, eq=False)
class Frame:
    """A single sample. Replayed images have no live desktop coordinates."""

    bgr: np.ndarray = field(repr=False)
    origin: tuple[int, int] | None = None
    window: Window | None = None
    timestamp_ns: int = field(default_factory=monotonic_ns)
    frame_id: str = field(default_factory=lambda: uuid4().hex)

    @property
    def size(self) -> tuple[int, int]:
        height, width = self.bgr.shape[:2]
        return width, height

    def to_image(self) -> Image.Image:
        return Image.fromarray(self.bgr[:, :, ::-1])

    def screen_point(self, x: int, y: int) -> tuple[int, int]:
        if self.origin is None:
            raise ValueError("Replay has no desktop coordinates.")
        width, height = self.size
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("Point outside captured area.")
        return self.origin[0] + x, self.origin[1] + y

    @classmethod
    def from_png(cls, path: Path) -> "Frame":
        with Image.open(path, formats=["PNG"]) as image:
            bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        return cls(bgr)
