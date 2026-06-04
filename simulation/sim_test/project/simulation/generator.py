# مولّد السيارات: تجربة برنولي مستقلة لكل اتجاه كل خطوة زمنية.

import random
from typing import Dict, List

from simulation.car import Car


# The four valid approach directions for a 4-way intersection.
VALID_DIRECTIONS: List[str] = ["N", "S", "E", "W"]

# Default rates used when the caller does not specify per-direction values.
DEFAULT_ARRIVAL_RATES: Dict[str, float] = {d: 0.3 for d in VALID_DIRECTIONS}

# DEFAULT_ARRIVAL_RATES: Dict[str, float] = {
#     "N": 0.0,
#     "S": 0.0,
#     "E": 0.8,
#     "W": 0.8,
# }

class CarGenerator:
    """مولّد سيارات بتجربة برنولي مستقلة لكل مسار — RNG بذرة ثابتة للتكرارية."""

    def __init__(
        self,
        arrival_rates: Dict[str, float] = None,
        seed: int = 42,
    ) -> None:
        if arrival_rates is None:
            arrival_rates = dict(DEFAULT_ARRIVAL_RATES)

        self.arrival_rates = self._validate(arrival_rates)
        self._rng = random.Random(seed)
        self._next_id: int = 1

    @staticmethod
    def _validate(rates: Dict[str, float]) -> Dict[str, float]:
        """التحقق من مفاتيح الاتجاهات ونطاق الاحتمالية [0.0, 1.0]؛ يُعيد rates بلا تعديل."""
        missing = [d for d in VALID_DIRECTIONS if d not in rates]
        if missing:
            raise ValueError(
                f"arrival_rates is missing directions: {missing}. "
                f"Expected all of {VALID_DIRECTIONS}."
            )

        extra = [d for d in rates if d not in VALID_DIRECTIONS]
        if extra:
            raise ValueError(
                f"arrival_rates contains unknown directions: {extra}. "
                f"Valid directions are {VALID_DIRECTIONS}."
            )

        for direction, rate in rates.items():
            if not 0.0 <= rate <= 1.0:
                raise ValueError(
                    f"Arrival rate for '{direction}' is {rate}. "
                    f"Must be between 0.0 and 1.0."
                )

        return rates

    def generate(self, current_time: int) -> List[Car]:
        """يُعيد السيارات الواصلة في هذه الخطوة عبر تجربة برنولي لكل اتجاه."""
        new_cars: List[Car] = []

        for direction in VALID_DIRECTIONS:
            if self._rng.random() < self.arrival_rates[direction]:
                car = Car(
                    car_id=self._next_id,
                    direction=direction,
                    arrival_time=current_time,
                )
                new_cars.append(car)
                self._next_id += 1

        return new_cars
