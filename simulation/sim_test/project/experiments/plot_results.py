"""
plot_results.py — Reads traffic_simulation.db and generates two comparison figures:
  Figure 1: 2×2 bar charts (wait time, queue length, throughput, cars left)
  Figure 2: 2×2 line charts (total queue, NS queue, EW queue, cumulative passed)

Run: python -m experiments.plot_results
Set RUN_ID = None to auto-select the most recent run.
"""

import os
import sqlite3
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# Set RUN_ID to an integer to pick a specific run, or None for the latest.
RUN_ID: Optional[int] = None
SHOW_PLOTS = True   # open interactive matplotlib window after saving

_HERE        = os.path.dirname(__file__)
_RESULTS_DIR = os.path.join(_HERE, "results")
_DB_PATH     = os.path.join(_RESULTS_DIR, "traffic_simulation.db")
_PLOTS_DIR   = os.path.join(_RESULTS_DIR, "plots")

# Controller colours match the Pygame visualiser; add entries for new controllers.
_CTRL_COLORS: Dict[str, str] = {
    "Fixed":   "#D2A046",   # amber  — matches C_FIXED_MODE
    "Fuzzy":   "#6EA0F5",   # blue   — matches C_FUZZY_MODE
    "Rule":    "#5AD25A",   # green  — matches C_SMART_MODE
    "Smart":   "#5AD25A",   # green  (alias used in some scenarios)
    "Q-Learn": "#B964F5",   # purple — matches C_Q_MODE
}

_DEFAULT_COLOR = "#AAAAAA"   # fallback for unknown controllers


def _ctrl_color(name: str) -> str:
    """Return the bar/line colour for a controller name."""
    return _CTRL_COLORS.get(name, _DEFAULT_COLOR)



def _get_connection() -> sqlite3.Connection:
    """Open a connection to the database, exiting with a clear message if missing."""
    if not os.path.exists(_DB_PATH):
        print(f"[plot] Database not found: {_DB_PATH}")
        print("[plot] Run the simulation first, then try again.")
        sys.exit(1)
    conn = sqlite3.connect(_DB_PATH)
    conn.row_factory = sqlite3.Row   # allows column access by name
    return conn


def resolve_run_id(run_id: Optional[int]) -> int:
    """Return run_id if given, otherwise the highest (most recent) id in the DB."""
    with _get_connection() as conn:
        if run_id is not None:
            row = conn.execute(
                "SELECT id FROM simulation_runs WHERE id = ?", (run_id,)
            ).fetchone()
            if row is None:
                print(f"[plot] run_id={run_id} not found in database.")
                sys.exit(1)
            return run_id

        row = conn.execute("SELECT MAX(id) FROM simulation_runs").fetchone()
        if row is None or row[0] is None:
            print("[plot] No runs found in the database.")
            sys.exit(1)
        return row[0]


def load_summary_data(run_id: int) -> Dict[str, str]:
    """Load summary metrics for run_id (joins simulation_runs + summary_metrics)."""
    with _get_connection() as conn:
        row = conn.execute(
            """
            SELECT
                r.run_timestamp,
                r.scenario_name,
                r.left_controller,
                r.right_controller,
                s.left_avg_wait,    s.right_avg_wait,
                s.left_avg_queue,   s.right_avg_queue,
                s.left_throughput,  s.right_throughput,
                s.left_cars_passed, s.right_cars_passed,
                s.left_cars_left,   s.right_cars_left
            FROM simulation_runs r
            JOIN summary_metrics s ON s.run_id = r.id
            WHERE r.id = ?
            """,
            (run_id,),
        ).fetchone()

    if row is None:
        print(f"[plot] No summary_metrics found for run_id={run_id}.")
        sys.exit(1)

    return {k: str(row[k]) if row[k] is not None else "0" for k in row.keys()}


def load_timeseries_data(run_id: int, scenario_name: str) -> Dict[str, List[Dict[str, str]]]:
    """Load timeseries_metrics for run_id, grouped by controller name."""
    with _get_connection() as conn:
        rows = conn.execute(
            """
            SELECT controller, timestep, total_queue, ns_queue, ew_queue, passed_cars
            FROM timeseries_metrics
            WHERE run_id = ?
            ORDER BY controller, timestep
            """,
            (run_id,),
        ).fetchall()

    if not rows:
        print(f"[plot] No timeseries_metrics found for run_id={run_id}.")
        return {}

    by_controller: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        ctrl = r["controller"]
        by_controller.setdefault(ctrl, []).append({
            "controller":    ctrl,
            "scenario_name": scenario_name,   # needed by plot_timeseries_lines
            "timestep":      str(r["timestep"]),
            "total_queue":   str(r["total_queue"]),
            "ns_queue":      str(r["ns_queue"]),
            "ew_queue":      str(r["ew_queue"]),
            "passed_cars":   str(r["passed_cars"]),
        })

    return by_controller



def _ensure_plots_dir() -> str:
    """Create experiments/results/plots/ if it does not exist."""
    os.makedirs(_PLOTS_DIR, exist_ok=True)
    return _PLOTS_DIR


def _apply_presentation_style() -> None:
    """Apply clean matplotlib style defaults; falls back gracefully if style unavailable."""
    preferred = ["seaborn-v0_8-whitegrid", "seaborn-whitegrid", "ggplot"]
    for style in preferred:
        try:
            plt.style.use(style)
            break
        except OSError:
            continue

    plt.rcParams.update({
        "figure.facecolor":  "#F8F8F8",
        "axes.facecolor":    "#FFFFFF",
        "axes.titlesize":    13,
        "axes.titleweight":  "bold",
        "axes.labelsize":    11,
        "xtick.labelsize":   10,
        "ytick.labelsize":   10,
        "legend.fontsize":   10,
        "figure.titlesize":  15,
        "figure.titleweight":"bold",
    })


def plot_summary_bars(
    summary_row: Dict[str, str],
    save_dir:    str,
) -> str:
    """Generate a 2×2 bar chart grid comparing both controllers. Saves to save_dir."""
    left_name  = summary_row["left_controller"]
    right_name = summary_row["right_controller"]
    names      = [left_name, right_name]
    colors     = [_ctrl_color(left_name), _ctrl_color(right_name)]

    def _f(key: str) -> float:
        v = summary_row.get(key, "") or "0"
        return float(v)

    metrics: List[Tuple[str, str, float, float]] = [
        ("Average Wait Time",
         "Steps per car",
         _f("left_avg_wait"),  _f("right_avg_wait")),
        ("Average Queue Length",
         "Cars waiting",
         _f("left_avg_queue"), _f("right_avg_queue")),
        ("Throughput",
         "Cars cleared per step",
         _f("left_throughput"), _f("right_throughput")),
        ("Cars Left in Queue",
         "Cars",
         _f("left_cars_left"),  _f("right_cars_left")),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        f"Controller Comparison — {left_name} vs {right_name}",
        y=1.01)

    for ax, (title, ylabel, left_val, right_val) in zip(axes.flat, metrics):
        bars = ax.bar(names, [left_val, right_val],
                      color=colors, width=0.45,
                      edgecolor="white", linewidth=0.8)

        for bar, val in zip(bars, [left_val, right_val]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(left_val, right_val) * 0.02,
                f"{val:.2f}",
                ha="center", va="bottom",
                fontsize=10, fontweight="bold",
            )

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
        ax.set_ylim(bottom=0,
                    top=max(left_val, right_val) * 1.25 if max(left_val, right_val) > 0
                    else 1)
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()

    save_path = os.path.join(save_dir, "summary_comparison.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[plot] Saved → {save_path}")
    return save_path


def plot_timeseries_lines(
    ts_data:  Dict[str, List[Dict[str, str]]],
    save_dir: str,
) -> str:
    """Generate a 2×2 line chart grid showing metrics over time. Saves to save_dir."""
    if not ts_data:
        print("[plot] No time-series data to plot.")
        return ""

    series_specs: List[Tuple[str, str, str]] = [
        ("Total Queue Over Time",    "Total queue (cars)",  "total_queue"),
        ("N-S Axis Queue Over Time", "N-S queue (cars)",    "ns_queue"),
        ("E-W Axis Queue Over Time", "E-W queue (cars)",    "ew_queue"),
        ("Cumulative Cars Passed",   "Cars passed",         "passed_cars"),
    ]

    first_rows  = next(iter(ts_data.values()))
    scenario    = first_rows[0]["scenario_name"] if first_rows else "—"
    controllers = sorted(ts_data.keys())

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"Simulation Timeline — {scenario}")

    for ax, (title, ylabel, col) in zip(axes.flat, series_specs):
        for ctrl in controllers:
            rows      = ts_data[ctrl]
            timesteps = [int(r["timestep"]) for r in rows]
            values    = [float(r[col])      for r in rows]

            ax.plot(timesteps, values,
                    label=ctrl,
                    color=_ctrl_color(ctrl),
                    linewidth=2.0,
                    alpha=0.85)

        ax.set_title(title)
        ax.set_xlabel("Simulation step")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()

    save_path = os.path.join(save_dir, "timeseries_comparison.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[plot] Saved → {save_path}")
    return save_path


def main() -> None:
    """Load data from SQLite, generate both chart figures, save, and optionally display."""
    _apply_presentation_style()
    plots_dir = _ensure_plots_dir()

    run_id = resolve_run_id(RUN_ID)
    print(f"Loaded data from database for run_id={run_id}")

    summary = load_summary_data(run_id)
    print(f"[plot] Run       : {summary['run_timestamp']}")
    print(f"[plot] Scenario  : {summary['scenario_name']}")
    print(f"[plot] Controllers: "
          f"{summary['left_controller']} vs {summary['right_controller']}")
    print(f"[plot] Output    : {plots_dir}")
    print()

    ts_data = load_timeseries_data(run_id, summary["scenario_name"])
    if not ts_data:
        print("[plot] Warning: no time-series data found. Only bar charts will be generated.")

    plot_summary_bars(summary, plots_dir)
    if ts_data:
        plot_timeseries_lines(ts_data, plots_dir)

    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()
