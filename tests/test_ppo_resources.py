"""Exercise job-scoped Windows resource readings without a real counter provider."""

from unittest import TestCase
from unittest.mock import Mock, patch

from src.ppo_resources import Resources, _gpu_usage


class ResourceTests(TestCase):
    def test_busiest_engine_sums_processes_but_separates_devices(self):
        readings = {"pid_1_luid_1_phys_0_eng_0_engtype_3D": 40,
                    "pid_2_luid_1_phys_0_eng_0_engtype_3D": 25,
                    "pid_3_luid_2_phys_0_eng_0_engtype_3D": 55,
                    "pid_1_luid_1_phys_0_eng_1_engtype_Copy": 30,
                    "pid_4_luid_1_phys_0_eng_0_engtype_3D": float("nan"),
                    "unexpected": 100}
        self.assertEqual(_gpu_usage(readings), 65)
        self.assertIsNone(_gpu_usage({}))
        readings["pid_2_luid_1_phys_0_eng_0_engtype_3D"] = 65
        self.assertEqual(_gpu_usage(readings), 100)

    def test_job_means_ignore_unavailable_counters_and_include_zero(self):
        profile = Resources()
        pdh = Mock(error=OSError)
        pdh.GetFormattedCounterValue.side_effect = [(0, 0), (0, 75), (0, 45)]
        engine = "pid_1_luid_1_phys_0_eng_0_engtype_3D"
        pdh.GetFormattedCounterArray.side_effect = [{engine: 50}, OSError(), {engine: 10}]
        with patch.object(profile._stop, "wait", side_effect=[False] * 3 + [True]):
            profile._collect(pdh)
        self.assertEqual(profile.view(), dict(samples=3, cpu_pct=40, gpu_pct=30,
                                             cpu_peak_pct=75, gpu_peak_pct=50))
        self.assertEqual(pdh.CollectQueryData.call_count, 4)
        pdh.CloseQuery.assert_called_once_with(pdh.OpenQuery.return_value)

    def test_missing_gpu_does_not_disable_cpu(self):
        profile = Resources()
        pdh = Mock(error=OSError)
        pdh.AddEnglishCounter.side_effect = [123, OSError()]
        pdh.GetFormattedCounterValue.return_value = (0, 5)
        with patch.object(profile._stop, "wait", side_effect=[False, True]):
            profile._collect(pdh)
        self.assertEqual(profile.view(), dict(samples=1, cpu_pct=5, gpu_pct=None,
                                             cpu_peak_pct=5, gpu_peak_pct=None))
        pdh.GetFormattedCounterArray.assert_not_called()

    def test_query_failure_releases_handle_and_stop_freezes_view(self):
        profile = Resources()
        pdh = Mock(error=OSError)
        pdh.CollectQueryData.side_effect = OSError()
        with patch.dict("sys.modules", win32pdh=pdh):
            profile._run()
        pdh.CloseQuery.assert_called_once_with(pdh.OpenQuery.return_value)
        profile._record(float("nan"), None)
        self.assertEqual(profile.view()["samples"], 0)
        profile._record(50, 60)
        snapshot = profile.view()
        profile.stop()
        profile._record(100, 100)
        self.assertEqual(profile.view(), snapshot)

    def test_unsupported_platform_and_thread_failure_leave_empty_view(self):
        profile = Resources()
        with patch.dict("sys.modules", win32pdh=None):
            profile.start()
            profile.stop()
        other = Resources()
        with patch("src.ppo_resources.Thread.start", side_effect=RuntimeError):
            other.start()
            other.stop()
        self.assertEqual(profile.view(), other.view())
        self.assertEqual(profile.view(), dict(samples=0, cpu_pct=None, gpu_pct=None,
                                             cpu_peak_pct=None, gpu_peak_pct=None))
