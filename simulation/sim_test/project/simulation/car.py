from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Car:
    """مركبة في قائمة الانتظار؛ تُسجَّل أوقات الوصول والمغادرة لحساب وقت الانتظار."""

    car_id: int
    direction: str          # 'N' | 'S' | 'E' | 'W'
    arrival_time: int
    departure_time: Optional[int] = field(default=None)

    @property
    def wait_time(self) -> Optional[int]:
        """وقت الانتظار بالخطوات؛ None إن لم تغادر بعد."""
        if self.departure_time is None:
            return None
        return self.departure_time - self.arrival_time

    def __repr__(self) -> str:
        return (
            f"Car(id={self.car_id}, dir={self.direction}, "
            f"arrived={self.arrival_time}, departed={self.departure_time})"
        )
