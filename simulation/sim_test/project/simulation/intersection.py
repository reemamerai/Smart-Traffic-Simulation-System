# تقاطع رباعي الاتجاهات: 4 قوائم انتظار + 4 إشارات؛ كل خطوة تُدخل سيارات وتُخرج الواقفة عند الأخضر.

from collections import deque
from typing import Dict, List, Deque

from simulation.car import Car
from simulation.traffic_light import TrafficLight, LightState


class Intersection:
    """تقاطع رباعي: يقبل السيارات في قوائم FIFO ويُفرّغ الأمامية عند الضوء الأخضر."""

    DIRECTIONS: List[str] = ["N", "S", "E", "W"]

    def __init__(self) -> None:
        self.queues: Dict[str, Deque[Car]] = {d: deque() for d in self.DIRECTIONS}

        # NS تبدأ خضراء، EW تبدأ حمراء (الطور 0)
        self.lights: Dict[str, TrafficLight] = {
            "N": TrafficLight("N", LightState.GREEN),
            "S": TrafficLight("S", LightState.GREEN),
            "E": TrafficLight("E", LightState.RED),
            "W": TrafficLight("W", LightState.RED),
        }

        self.departed_cars: List[Car] = []

    def enqueue_cars(self, cars: List[Car]) -> None:
        """Add newly generated cars to the back of their lane's queue."""
        for car in cars:
            self.queues[car.direction].append(car)

    def tick(self, current_time: int) -> List[Car]:
        """خطوة واحدة: يُقدّم عداد كل إشارة ويُخرج سيارة واحدة من كل مسار أخضر."""
        just_departed: List[Car] = []

        for direction, light in self.lights.items():
            light.tick()

            if light.is_green and self.queues[direction]:
                car = self.queues[direction].popleft()
                car.departure_time = current_time
                self.departed_cars.append(car)
                just_departed.append(car)

        return just_departed

    def queue_lengths(self) -> Dict[str, int]:
        """Return the number of waiting cars per direction."""
        return {d: len(q) for d, q in self.queues.items()}

    def total_waiting(self) -> int:
        """Return the total number of cars currently waiting at all lanes."""
        return sum(len(q) for q in self.queues.values())

    def __repr__(self) -> str:
        ql = self.queue_lengths()
        return f"Intersection(queues={ql}, lights={list(self.lights.values())})"
