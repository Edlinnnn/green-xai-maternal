"""Energy measurement.

We record ENERGY (kWh) and convert to CO2 ourselves (kWh x grid intensity), so the same
measurement can be re-expressed for any grid (sensitivity analysis) and the conference
paper's fixed 820 gCO2e/kWh is applied transparently.

Sub-second operations sit inside CodeCarbon's measurement noise, so `measure()` repeats
the operation until it has run for at least `min_measure_seconds` and divides.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable

from .config import Cfg


@dataclass
class Measurement:
    kwh: float          # energy per single call
    seconds: float      # wall-clock per single call
    cpu_seconds: float  # process CPU time per single call
    repeats: int
    backend: str


class EnergyMeter:
    def __init__(self, cfg: Cfg):
        e = cfg["energy"]
        self.backend = e["backend"]
        self.iso = e["country_iso_code"]
        self.min_s = float(e["min_measure_seconds"])
        self.max_rep = int(e["max_repeats"])
        self.tdp = float(e["fallback_cpu_tdp_watts"])
        if self.backend == "codecarbon":
            try:
                import codecarbon  # noqa: F401
            except ImportError:
                print("[gxai] codecarbon not installed -> using time-based fallback")
                self.backend = "time"

    def _tracker(self):
        from codecarbon import OfflineEmissionsTracker

        logging.getLogger("codecarbon").setLevel(logging.ERROR)
        kw = dict(country_iso_code=self.iso, measure_power_secs=1, save_to_file=False, log_level="error")
        try:
            return OfflineEmissionsTracker(allow_multiple_runs=True, **kw)
        except TypeError:
            return OfflineEmissionsTracker(**kw)

    def measure(self, fn: Callable[[], object], amortise: bool = True) -> Measurement:
        """Run fn (repeatedly if amortise) and return per-call energy/time."""
        tracker = None
        if self.backend == "codecarbon":
            try:
                tracker = self._tracker()
                tracker.start()
            except Exception as exc:  # pragma: no cover
                print(f"[gxai] codecarbon failed ({exc}); falling back to time backend")
                self.backend, tracker = "time", None
        t0, c0, n = time.perf_counter(), time.process_time(), 0
        while True:
            fn()
            n += 1
            if not amortise or (time.perf_counter() - t0) >= self.min_s or n >= self.max_rep:
                break
        wall, cpu = time.perf_counter() - t0, time.process_time() - c0
        if tracker is not None:
            tracker.stop()
            kwh = float(tracker.final_emissions_data.energy_consumed)
        else:
            kwh = self.tdp * cpu / 3600.0 / 1000.0
        return Measurement(kwh / n, wall / n, cpu / n, n, self.backend)


def co2_grams(kwh: float, intensity_g_per_kwh: float) -> float:
    return kwh * intensity_g_per_kwh
