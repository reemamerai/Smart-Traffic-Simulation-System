"""
csv_export.py — Appends simulation results to two CSV files in experiments/results/:
  results_summary.csv    — one row per run (final metrics)
  results_timeseries.csv — one row per step per controller
"""

import csv
import os
from datetime import datetime
from typing import List, Optional

from simulation.metrics import Metrics
from simulation.car import Car


_RESULTS_DIR    = os.path.join(os.path.dirname(__file__), "results")
_SUMMARY_CSV    = os.path.join(_RESULTS_DIR, "results_summary.csv")
_TIMESERIES_CSV = os.path.join(_RESULTS_DIR, "results_timeseries.csv")

_SUMMARY_FIELDS = [
    "run_timestamp", "scenario_name", "left_controller", "right_controller",
    "left_avg_wait", "right_avg_wait", "left_avg_queue", "right_avg_queue",
    "left_throughput", "right_throughput", "left_cars_passed", "right_cars_passed",
    "left_cars_left", "right_cars_left",
]

_TIMESERIES_FIELDS = [
    "run_timestamp", "scenario_name", "controller",
    "timestep", "total_queue", "ns_queue", "ew_queue", "passed_cars",
]


def export_run_results(
    scenario_name: str,
    left_name:     str,
    right_name:    str,
    left_metrics:  Metrics,
    right_metrics: Metrics,
) -> None:
    """Export one completed run to both CSV files. Call once after the simulation finishes."""
    ensure_results_folder()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    append_summary_csv(
        timestamp, scenario_name,
        left_name, right_name,
        left_metrics, right_metrics,
    )
    append_timeseries_csv(timestamp, scenario_name, left_name,  left_metrics)
    append_timeseries_csv(timestamp, scenario_name, right_name, right_metrics)


def ensure_results_folder() -> str:
    """
    Create the results folder if it does not already exist.

    Returns:
        Absolute path to the results folder.
    """
    os.makedirs(_RESULTS_DIR, exist_ok=True)
    return _RESULTS_DIR


def append_summary_csv(
    timestamp:     str,
    scenario_name: str,
    left_name:     str,
    right_name:    str,
    left_metrics:  Metrics,
    right_metrics: Metrics,
) -> None:
    """Append one summary row to results_summary.csv (writes header if file is new)."""
    write_header = not os.path.exists(_SUMMARY_CSV)

    row = {
        "run_timestamp":    timestamp,
        "scenario_name":    scenario_name,
        "left_controller":  left_name,
        "right_controller": right_name,
        "left_avg_wait":    _round(left_metrics.average_wait_time()),
        "right_avg_wait":   _round(right_metrics.average_wait_time()),
        "left_avg_queue":   _round(left_metrics.average_queue_length()),
        "right_avg_queue":  _round(right_metrics.average_queue_length()),
        "left_throughput":  _round(left_metrics.throughput()),
        "right_throughput": _round(right_metrics.throughput()),
        "left_cars_passed": left_metrics.total_passed,
        "right_cars_passed":right_metrics.total_passed,
        "left_cars_left":   left_metrics.cars_left_in_queue,
        "right_cars_left":  right_metrics.cars_left_in_queue,
    }

    with open(_SUMMARY_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_SUMMARY_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def append_timeseries_csv(
    timestamp:     str,
    scenario_name: str,
    controller:    str,
    metrics:       Metrics,
) -> None:
    """
    Append one row per simulation step to results_timeseries.csv.
    Tracks total_queue, ns_queue, ew_queue, and cumulative passed_cars.
    """
    write_header = not os.path.exists(_TIMESERIES_CSV)

    departed_sorted: List[Car] = sorted(
        (c for c in metrics._departed_cars if c.departure_time is not None),
        key=lambda c: c.departure_time,  # type: ignore[arg-type]
    )
    passed_so_far = 0
    dep_pointer   = 0

    with open(_TIMESERIES_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_TIMESERIES_FIELDS)
        if write_header:
            writer.writeheader()

        for snap in metrics._queue_snapshots:
            t  = snap["timestep"]
            n  = snap.get("N", 0)
            s  = snap.get("S", 0)
            e  = snap.get("E", 0)
            w  = snap.get("W", 0)

            while (dep_pointer < len(departed_sorted)
                   and departed_sorted[dep_pointer].departure_time <= t):
                passed_so_far += 1
                dep_pointer   += 1

            writer.writerow({
                "run_timestamp": timestamp,
                "scenario_name": scenario_name,
                "controller":    controller,
                "timestep":      t,
                "total_queue":   n + s + e + w,
                "ns_queue":      n + s,
                "ew_queue":      e + w,
                "passed_cars":   passed_so_far,
            })


def _round(value: Optional[float], ndigits: int = 4) -> str:
    """Round float to ndigits for CSV output; returns '' if value is None."""
    if value is None:
        return ""
    return str(round(value, ndigits))
