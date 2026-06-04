# جمع إحصاءات أداء المحاكاة — record_* كل خطوة، ثم summary() بعد الانتهاء.

from typing import Dict, List, Optional

from simulation.car import Car


# Directions used to initialise per-direction accumulators.
# Must match the directions defined in intersection.py.
DIRECTIONS: List[str] = ["N", "S", "E", "W"]


class Metrics:
    """مُجمِّع إحصاءات المحاكاة: تسجيل كل خطوة ثم حساب المتوسطات والتقرير النهائي."""

    def __init__(self) -> None:
        self._generated_cars: List[Car] = []
        self._departed_cars: List[Car] = []
        # {"timestep": t, "N": n, "S": n, "E": n, "W": n}
        self._queue_snapshots: List[Dict[str, int]] = []


    def record_generated(self, cars: List[Car]) -> None:
        """Register cars that were just created by the generator this timestep."""
        self._generated_cars.extend(cars)

    def record_departed(self, cars: List[Car]) -> None:
        """Register cars that just cleared the intersection this timestep."""
        self._departed_cars.extend(cars)

    def record_snapshot(self, timestep: int, queue_lengths: Dict[str, int]) -> None:
        """Store the queue lengths observed at the end of this timestep."""
        self._queue_snapshots.append({"timestep": timestep, **queue_lengths})

    @property
    def total_generated(self) -> int:
        """Total number of cars spawned by the generator during the run."""
        return len(self._generated_cars)

    @property
    def total_passed(self) -> int:
        """Total number of cars that successfully cleared the intersection."""
        return len(self._departed_cars)

    @property
    def cars_left_in_queue(self) -> int:
        """Cars still waiting at simulation end (generated - departed)."""
        return self.total_generated - self.total_passed

    def average_wait_time(self) -> Optional[float]:
        """Mean wait time (timesteps) across departed cars. None if no data."""
        wait_times = [c.wait_time for c in self._departed_cars if c.wait_time is not None]
        if not wait_times:
            return None
        return sum(wait_times) / len(wait_times)

    def max_wait_time(self) -> Optional[int]:
        """أطول وقت انتظار مُسجَّل؛ None إن لم تغادر أي سيارة."""
        wait_times = [c.wait_time for c in self._departed_cars if c.wait_time is not None]
        return max(wait_times) if wait_times else None

    def throughput(self) -> Optional[float]:
        """Cars cleared per timestep (total_passed / steps). None if no data."""
        if not self._queue_snapshots:
            return None
        return self.total_passed / len(self._queue_snapshots)

    def average_queue_length(self) -> Optional[float]:
        """Mean total queue (all directions summed) across all timestep snapshots."""
        if not self._queue_snapshots:
            return None
        totals = [
            sum(v for k, v in snap.items() if k != "timestep")
            for snap in self._queue_snapshots
        ]
        return sum(totals) / len(totals)

    def queue_length_per_direction(self) -> Optional[Dict[str, float]]:
        """Mean queue length per direction averaged over all snapshots. None if no data."""
        if not self._queue_snapshots:
            return None

        totals: Dict[str, float] = {d: 0.0 for d in DIRECTIONS}
        for snap in self._queue_snapshots:
            for direction in DIRECTIONS:
                totals[direction] += snap.get(direction, 0)

        n = len(self._queue_snapshots)
        return {d: totals[d] / n for d in DIRECTIONS}

    def summary(self) -> str:
        """Return a formatted report of all metrics for this run."""
        per_dir = self.queue_length_per_direction()

        lines = [
            "=" * 42,
            "  SIMULATION METRICS SUMMARY",
            "=" * 42,
            "  Traffic volume",
            f"    Total generated      : {self.total_generated} cars",
            f"    Total passed         : {self.total_passed} cars",
            f"    Cars left in queue   : {self.cars_left_in_queue} cars",
            "  Wait time (departed cars)",
            _fmt("    Average wait time    : {:.2f} steps", self.average_wait_time()),
            _fmt("    Max wait time        : {} steps",     self.max_wait_time()),
            "  Queue lengths (avg across all timesteps)",
            _fmt("    Overall average      : {:.2f} cars",  self.average_queue_length()),
            _fmt("    Throughput rate      : {:.3f} cars/step", self.throughput()),
        ]

        if per_dir is not None:
            lines.append("  Per-direction average queue length")
            for direction in DIRECTIONS:
                lines.append(f"    {direction}                    : {per_dir[direction]:.2f} cars")
        else:
            lines.append("  Per-direction queue      : N/A")

        lines.append("=" * 42)
        return "\n".join(lines)



def _fmt(template: str, value: Optional[object]) -> str:
    """تنسيق سطر مقياس؛ يستبدل None بـ N/A."""
    if value is None:
        label = template.split(":")[0]
        return f"{label}: N/A"
    return template.format(value)
