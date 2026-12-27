"""Optional, machine-wide Windows performance counters for one PPO job."""

from math import isfinite
from threading import Event, Lock, Thread


def _gpu_usage(readings):
    """Sum process shares on each physical engine, then take the busiest."""
    engines = {}
    for name, value in readings.items():
        # pid_N_luid_H_L_phys_P_eng_E_engtype_KIND
        engine = name.partition("_luid_")[2]
        if engine and isfinite(value) and value >= 0:
            engines[engine] = engines.get(engine, 0) + value
    return min(100, max(engines.values())) if engines else None


class Resources:
    """Keep only running totals. The dashboard never waits for a counter read."""

    def __init__(self):
        self._stop = Event()
        self._lock = Lock()
        self._thread = None
        self._samples = 0
        self._totals = dict(cpu=0.0, gpu=0.0)
        self._counts = dict(cpu=0, gpu=0)
        self._peaks = dict(cpu=None, gpu=None)

    def start(self):
        if self._thread is not None or self._stop.is_set():
            return
        self._thread = Thread(target=self._run, daemon=True, name="PPO resources")
        try:
            self._thread.start()
        except RuntimeError:
            self._thread = None

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=0.1)

    def view(self):
        with self._lock:
            result = dict(samples=self._samples)
            for key, count in self._counts.items():
                result[key + "_pct"] = self._totals[key] / count if count else None
                result[key + "_peak_pct"] = self._peaks[key]
            return result

    def _record(self, cpu, gpu):
        with self._lock:
            if self._stop.is_set():
                return
            recorded = False
            for key, value in (("cpu", cpu), ("gpu", gpu)):
                if value is not None and isfinite(value) and 0 <= value <= 100:
                    self._totals[key] += value
                    self._counts[key] += 1
                    self._peaks[key] = max(self._peaks[key] or 0, value)
                    recorded = True
            self._samples += int(recorded)

    def _run(self):
        try:
            import win32pdh
        except ImportError:
            return
        try:
            self._collect(win32pdh)
        except (AttributeError, OSError, win32pdh.error):
            # Missing counters or a failed query must never interrupt a job.
            return

    def _collect(self, pdh):
        def optional(fn, *args):
            try:
                return fn(*args)
            except (OSError, pdh.error):
                return None

        query = pdh.OpenQuery()
        try:
            cpu = optional(pdh.AddEnglishCounter, query, r"\Processor(_Total)\% Processor Time")
            gpu = optional(pdh.AddEnglishCounter, query, r"\GPU Engine(*)\Utilization Percentage")
            if cpu is None and gpu is None:
                return
            pdh.CollectQueryData(query)  # Rate counters need an initial reading.
            while not self._stop.wait(1.0):
                pdh.CollectQueryData(query)
                usage = optional(pdh.GetFormattedCounterValue, cpu, pdh.PDH_FMT_DOUBLE) if cpu is not None else None
                engines = optional(pdh.GetFormattedCounterArray, gpu, pdh.PDH_FMT_DOUBLE) if gpu is not None else None
                self._record(usage[1] if usage else None, _gpu_usage(engines) if engines else None)
        finally:
            pdh.CloseQuery(query)
