# آلة حالات إشارة مرور واحدة — المُتحكم هو من يقرر وقت تغيير الحالة.

from enum import Enum


class LightState(Enum):
    """Possible states of a traffic light."""
    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"


class TrafficLight:
    """إشارة مرور لمسار واحد — تتبع الحالة الحالية ومدتها؛ التوقيت يديره المُتحكم."""

    def __init__(self, direction: str, initial_state: LightState = LightState.RED) -> None:
        self.direction = direction
        self.state: LightState = initial_state
        self.time_in_state: int = 0

    def set_state(self, new_state: LightState) -> None:
        """تغيير الحالة وإعادة العداد — يُستدعى من المُتحكم."""
        if new_state != self.state:
            self.state = new_state
            self.time_in_state = 0

    def tick(self) -> None:
        """Advance the in-state timer by one timestep."""
        self.time_in_state += 1

    @property
    def is_green(self) -> bool:
        """True when cars are allowed to pass through."""
        return self.state == LightState.GREEN

    def __repr__(self) -> str:
        return f"TrafficLight({self.direction}, {self.state.value}, t={self.time_in_state})"
