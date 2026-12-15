"""Resolve Windows client coordinates in the active capture DPI context."""

from dataclasses import dataclass


# Allow small borderless overscan only if the client covers the entire display.
MAX_OVERSCAN_PX = 4


class WindowNotFoundError(RuntimeError):
    """The requested window is unavailable or cannot be captured reliably."""


@dataclass(frozen=True)
class Window:
    handle: int
    client: tuple[int, int, int, int]  # left, top, exclusive right and bottom

    def capture_box(self, monitors) -> tuple[int, int, int, int]:
        left, top, right, bottom = self.client
        for display in monitors:
            x, y = display["left"], display["top"]
            end_x, end_y = x + display["width"], y + display["height"]
            if x <= left and y <= top and right <= end_x and bottom <= end_y:
                return self.client
            overflow = (x - left, y - top, right - end_x, bottom - end_y)
            if all(0 <= edge <= MAX_OVERSCAN_PX for edge in overflow):
                return x, y, end_x, end_y
        raise WindowNotFoundError("Move the game fully onto one display.")


def find_window(title: str) -> Window:
    try:
        import win32gui
    except ImportError as exc:
        raise WindowNotFoundError(
            "Window capture requires Windows and pywin32. Install requirements.txt."
        ) from exc

    handles = []

    def collect(hwnd, _):
        if win32gui.IsWindowVisible(hwnd) and win32gui.GetWindowText(hwnd) == title:
            handles.append(hwnd)

    try:
        win32gui.EnumWindows(collect, None)
        if not handles:
            raise WindowNotFoundError(f'No visible window named "{title}".')
        if len(handles) > 1:
            raise WindowNotFoundError(f'Multiple windows named "{title}".')
        hwnd = handles[0]
        if win32gui.IsIconic(hwnd) or win32gui.GetForegroundWindow() != hwnd:
            raise WindowNotFoundError(f'Restore "{title}" and bring it to the foreground.')
        _, _, width, height = win32gui.GetClientRect(hwnd)
        if width <= 0 or height <= 0:
            raise WindowNotFoundError(f'Empty client area for "{title}".')
        left, top = win32gui.ClientToScreen(hwnd, (0, 0))
        return Window(hwnd, (left, top, left + width, top + height))
    except win32gui.error as exc:
        raise WindowNotFoundError(f'Could not measure "{title}": {exc}') from exc
