# محرك المحاكاة: توليد سيارات → تحديث إشارات → tick التقاطع → تسجيل مقاييس.

from typing import Optional

from simulation.car import Car
from simulation.generator import CarGenerator
from simulation.intersection import Intersection
from simulation.metrics import Metrics


class Simulator:
    """حلقة المحاكاة الزمنية المنفصلة: توليد → إدخال → تحكم → tick → مقاييس."""

    def __init__(
        self,
        intersection: Intersection,
        generator: CarGenerator,
        controller,               # أي مُتحكم يمتلك update(intersection, t)
        metrics: Optional[Metrics] = None,
    ) -> None:
        self.intersection = intersection
        self.generator = generator
        self.controller = controller
        self.metrics: Metrics = metrics if metrics is not None else Metrics()
        self.current_time: int = 0

    def step(self) -> None:
        """خطوة محاكاة واحدة: توليد → إدخال → تحكم → tick → مقاييس."""
        t = self.current_time

        new_cars = self.generator.generate(t)           # 1. توليد
        self.intersection.enqueue_cars(new_cars)        # 2. إدخال
        self.metrics.record_generated(new_cars)         # 2a. إحصاء
        self.controller.update(self.intersection, t)    # 3. تحكم
        departed = self.intersection.tick(t)            # 4. tick
        self.metrics.record_snapshot(t, self.intersection.queue_lengths())
        self.metrics.record_departed(departed)

        self.current_time += 1

    def run(self, steps: int, verbose: bool = False) -> Metrics:
        """تشغيل المحاكاة لعدد محدد من الخطوات؛ يُعيد كائن Metrics."""
        for _ in range(steps):
            self.step()
            if verbose:
                ql = self.intersection.queue_lengths()
                lights = {d: l.state.value[0] for d, l in self.intersection.lights.items()}
                print(
                    f"t={self.current_time - 1:4d} | "
                    f"queues={ql} | lights={lights}"
                )

        return self.metrics
