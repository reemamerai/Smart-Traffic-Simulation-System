"""
db.py — SQLite database module for traffic simulation results.

Database file: experiments/results/traffic_simulation.db

Tables:
  - simulation_runs    : one row per experiment run
  - summary_metrics    : aggregate metrics per run
  - timeseries_metrics : per-timestep metrics per run
"""

import sqlite3
import os

# Path to the database file (relative to this file's location)
_DB_PATH = os.path.join(os.path.dirname(__file__), "results", "traffic_simulation.db")


def _connect():
    """Return a connection to the database."""
    return sqlite3.connect(_DB_PATH)


def init_db():
    """Create the database and all tables if they don't already exist."""
    with _connect() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS simulation_runs (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                run_timestamp    TEXT,
                scenario_name    TEXT,
                left_controller  TEXT,
                right_controller TEXT
            );

            CREATE TABLE IF NOT EXISTS summary_metrics (
                id                INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id            INTEGER,
                left_avg_wait     REAL,
                right_avg_wait    REAL,
                left_avg_queue    REAL,
                right_avg_queue   REAL,
                left_throughput   REAL,
                right_throughput  REAL,
                left_cars_passed  INTEGER,
                right_cars_passed INTEGER,
                left_cars_left    INTEGER,
                right_cars_left   INTEGER
            );

            CREATE TABLE IF NOT EXISTS timeseries_metrics (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id      INTEGER,
                controller  TEXT,
                timestep    INTEGER,
                total_queue INTEGER,
                ns_queue    INTEGER,
                ew_queue    INTEGER,
                passed_cars INTEGER
            );
        """)


def insert_run(run_timestamp, scenario_name, left_controller, right_controller):
    """
    Insert a new simulation run record.

    Returns:
        run_id (int): the auto-generated ID for this run.
    """
    with _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO simulation_runs
                (run_timestamp, scenario_name, left_controller, right_controller)
            VALUES (?, ?, ?, ?)
            """,
            (run_timestamp, scenario_name, left_controller, right_controller),
        )
        return cursor.lastrowid


def insert_summary(
    run_id,
    left_avg_wait,
    right_avg_wait,
    left_avg_queue,
    right_avg_queue,
    left_throughput,
    right_throughput,
    left_cars_passed,
    right_cars_passed,
    left_cars_left,
    right_cars_left,
):
    """Insert summary metrics for a completed simulation run."""
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO summary_metrics (
                run_id,
                left_avg_wait,  right_avg_wait,
                left_avg_queue, right_avg_queue,
                left_throughput, right_throughput,
                left_cars_passed, right_cars_passed,
                left_cars_left,  right_cars_left
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                left_avg_wait,  right_avg_wait,
                left_avg_queue, right_avg_queue,
                left_throughput, right_throughput,
                left_cars_passed, right_cars_passed,
                left_cars_left,  right_cars_left,
            ),
        )


def insert_timeseries_batch(run_id, controller, rows):
    """
    Insert a list of timeseries rows efficiently using executemany.

    Args:
        run_id     (int)  : foreign key to simulation_runs.
        controller (str)  : controller label, e.g. 'Fixed' or 'Smart'.
        rows       (list) : list of dicts with keys:
                            timestep, total_queue, ns_queue, ew_queue, passed_cars
    """
    data = [
        (
            run_id,
            controller,
            r["timestep"],
            r["total_queue"],
            r["ns_queue"],
            r["ew_queue"],
            r["passed_cars"],
        )
        for r in rows
    ]
    with _connect() as conn:
        conn.executemany(
            """
            INSERT INTO timeseries_metrics
                (run_id, controller, timestep, total_queue, ns_queue, ew_queue, passed_cars)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            data,
        )
