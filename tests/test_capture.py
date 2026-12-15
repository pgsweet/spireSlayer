import sys
import unittest
from unittest.mock import Mock, patch

import mss
import numpy as np

from src.capture import ScreenCapture, WindowNotFoundError
from src.capture.window import Window, find_window


DISPLAY = dict(left=0, top=0, width=2560, height=1440)
SECOND = dict(left=2560, top=209, width=1920, height=1080)


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.gui = Mock(error=OSError)
        self.enterContext(patch.dict(sys.modules, win32gui=self.gui))
        self.titles = {1: "Game - browser", 2: "Game"}
        self.gui.EnumWindows.side_effect = self.enumerate_windows
        self.gui.IsWindowVisible.return_value = True
        self.gui.GetWindowText.side_effect = self.titles.get
        self.gui.IsIconic.return_value = False
        self.gui.GetForegroundWindow.return_value = 2
        self.gui.GetClientRect.return_value = (0, 0, 800, 600)
        self.gui.ClientToScreen.return_value = (-1600, 80)

    def enumerate_windows(self, callback, param):
        for hwnd in self.titles:
            callback(hwnd, param)

    def test_exact_title_and_client_origin(self):
        self.assertEqual(find_window("Game"), Window(2, (-1600, 80, -800, 680)))
        self.gui.ClientToScreen.assert_called_once_with(2, (0, 0))
        self.gui.GetWindowRect.assert_not_called()

    def test_missing_hidden_and_duplicate(self):
        with self.assertRaises(WindowNotFoundError):
            find_window("browser")
        self.titles[1] = "Game"
        with self.assertRaisesRegex(WindowNotFoundError, "Multiple"):
            find_window("Game")
        self.gui.IsWindowVisible.side_effect = lambda handle: handle == 2
        self.assertEqual(find_window("Game").handle, 2)

    def test_unavailable_or_invalid_client(self):
        for function, result in [
            ("IsIconic", True), ("GetForegroundWindow", 1),
            ("GetClientRect", (0, 0, 0, 20)), ("GetClientRect", (0, 0, 20, 0)),
        ]:
            with self.subTest(function=function, result=result):
                with patch.object(self.gui, function, return_value=result):
                    with self.assertRaises(WindowNotFoundError):
                        find_window("Game")
        self.gui.ClientToScreen.side_effect = OSError("closed")
        with self.assertRaisesRegex(WindowNotFoundError, "closed"):
            find_window("Game")

    def test_borderless_overflow_at_display_edges(self):
        for box in [(0, 0, 2562, 1440), (-1, 0, 2561, 1440), (0, 0, 2560, 1440)]:
            with self.subTest(box=box):
                self.assertEqual(Window(1, box).capture_box([DISPLAY, SECOND]),
                                 (0, 0, 2560, 1440))
        for box in [(2500, 300, 3100, 700), (0, 0, 4480, 1440), (-80, 10, 500, 300)]:
            with self.subTest(box=box), self.assertRaises(WindowNotFoundError):
                Window(1, box).capture_box([DISPLAY, SECOND])


class CaptureTests(unittest.TestCase):
    def setUp(self):
        backend = self.enterContext(patch("mss.MSS"))
        self.desktop = backend.return_value.__enter__.return_value
        monitor = dict(left=-1600, top=80, width=2, height=1)
        self.desktop.monitors = [dict(DISPLAY), monitor]
        self.desktop.grab.return_value = mss.ScreenShot(
            bytearray([11, 22, 33, 0, 44, 55, 66, 255]), monitor
        )
        self.window = Window(2, (-1600, 80, -1598, 81))
        self.find = self.enterContext(
            patch("src.capture.screen_capture.find_window", return_value=self.window)
        )

    def test_single_grab_pixels_and_geometry(self):
        frame = ScreenCapture(window_title="Game").capture()
        self.assertEqual(frame.window, self.window)
        self.assertEqual(frame.screen_point(1, 0), (-1599, 80))
        for point in [(-1, 0), (0, -1), (2, 0), (0, 1)]:
            with self.assertRaises(ValueError):
                frame.screen_point(*point)
        self.assertTrue(frame.bgr.flags.c_contiguous)
        np.testing.assert_array_equal(frame.bgr, [[[11, 22, 33], [44, 55, 66]]])
        image = frame.to_image()
        self.assertEqual(image.getpixel((0, 0)), (33, 22, 11))
        image.putpixel((1, 0), (0, 0, 0))
        self.assertEqual(frame.to_image().getpixel((1, 0)), (66, 55, 44))
        self.desktop.grab.assert_called_once_with(self.window.client)

    def test_monitor_api_and_invalid_indices(self):
        self.assertEqual(ScreenCapture().get_image().size, (2, 1))
        self.desktop.grab.assert_called_with(self.desktop.monitors[1])
        self.assertEqual(ScreenCapture(0).get_frame().shape, (1, 2, 3))
        self.desktop.grab.assert_called_with(self.desktop.monitors[0])
        for index in [-1, 2]:
            with self.assertRaises(ValueError):
                ScreenCapture(index).capture()
        self.assertEqual(self.desktop.grab.call_count, 2)
        self.find.assert_not_called()

    def test_invalid_title_never_falls_back(self):
        self.find.side_effect = WindowNotFoundError("missing")
        with self.assertRaises(WindowNotFoundError):
            ScreenCapture(window_title="Game").capture()
        with self.assertRaises(ValueError):
            ScreenCapture(window_title=" ").capture()
        self.desktop.grab.assert_not_called()

    def test_change_during_grab_discards_pixels_and_allows_retry(self):
        for after in [Window(3, self.window.client), Window(2, (-1599, 80, -1597, 81)),
                      WindowNotFoundError("focus lost")]:
            with self.subTest(after=after):
                self.find.side_effect = [self.window, after, self.window, self.window]
                capture = ScreenCapture(window_title="Game")
                with self.assertRaises(WindowNotFoundError):
                    capture.capture()
                self.assertEqual(capture.capture().window, self.window)
