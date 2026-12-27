"""CPU benchmark invariants, without altering the test runner's affinity."""
import sys
from unittest import TestCase
from unittest.mock import Mock, call, patch

from tests import cpu_affinity as cpu


class CpuAffinityTests(TestCase):
    def setUp(self):
        self.api = Mock()
        self.api.GetCurrentProcess.return_value = 99
        self.process = Mock()
        self.process.GetProcessAffinityMask.return_value = (0b11101111, 0xff)
        self.enterContext(patch.dict(sys.modules, win32api=self.api, win32process=self.process))
        self.enterContext(patch.object(cpu, "_cores", return_value=[0b101, 0b1010, 0x30, 0xc0]))

    def test_split_keeps_siblings_together_and_excludes_partial_core(self):
        self.assertEqual(cpu.split_masks(1), (0xf, 0xc0))
        self.assertEqual(cpu.split_masks(2), (0x5, 0xca))
        for cores in (-1, 0, 3, True, 1.5):
            with self.subTest(cores=cores), self.assertRaises(ValueError):
                cpu.split_masks(cores)

    def test_invalid_mask_leaves_process_unchanged(self):
        for mask in (0, -1, 0x10, 0xff, True):
            with self.subTest(mask=mask), self.assertRaises(ValueError), cpu.affinity(mask):
                self.fail("Invalid mask accepted")
        self.process.SetProcessAffinityMask.assert_not_called()

    def test_restores_on_failure(self):
        with self.assertRaisesRegex(RuntimeError, "worker failed"), cpu.affinity(0xf):
            self.process.SetProcessAffinityMask.assert_called_once_with(99, 0xf)
            raise RuntimeError("worker failed")
        self.assertEqual(self.process.SetProcessAffinityMask.call_args_list, [call(99, 0xf), call(99, 0xef)])
