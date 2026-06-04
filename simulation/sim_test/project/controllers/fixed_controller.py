# مُتحكم ثابت: يتناوب بين طورَي NS وEW بموقت ثابت — خط الأساس للمقارنة.

from simulation.intersection import Intersection
from simulation.traffic_light import LightState


class FixedController:
    """مُتحكم بدورة ثابتة: 4 أطوار (NS أخضر، NS أصفر، EW أخضر، EW أصفر) بلا نظر للطابور."""

    # Maps each sub-phase to the light state for each direction group
    _PHASE_STATES = [
        # phase 0: NS green, EW red
        {"N": LightState.GREEN,  "S": LightState.GREEN,
         "E": LightState.RED,    "W": LightState.RED},
        # phase 1: NS yellow, EW red
        {"N": LightState.YELLOW, "S": LightState.YELLOW,
         "E": LightState.RED,    "W": LightState.RED},
        # phase 2: EW green, NS red
        {"N": LightState.RED,    "S": LightState.RED,
         "E": LightState.GREEN,  "W": LightState.GREEN},
        # phase 3: EW yellow, NS red
        {"N": LightState.RED,    "S": LightState.RED,
         "E": LightState.YELLOW, "W": LightState.YELLOW},
    ]

    def __init__(self, green_duration: int = 10, yellow_duration: int = 3) -> None:
        if green_duration < 1 or yellow_duration < 1:
            raise ValueError("Durations must be at least 1 timestep.")
        self.green_duration = green_duration
        self.yellow_duration = yellow_duration

        self._phase: int = 0
        self._phase_timer: int = 0

    def _phase_duration(self, phase: int) -> int:
        """Return how long the given phase should last."""
        # Even phases are green; odd phases are yellow
        return self.green_duration if phase % 2 == 0 else self.yellow_duration

    def update(self, intersection: Intersection, current_time: int) -> None:
        """Called once per timestep by the Simulator."""
        if self._phase_timer == 0:
            self._apply_phase(intersection)

        self._phase_timer += 1

        if self._phase_timer >= self._phase_duration(self._phase):
            self._phase = (self._phase + 1) % len(self._PHASE_STATES)
            self._phase_timer = 0
            self._apply_phase(intersection)

    def _apply_phase(self, intersection: Intersection) -> None:
        """Push the light states for the current phase to the intersection."""
        states = self._PHASE_STATES[self._phase]
        for direction, state in states.items():
            intersection.lights[direction].set_state(state)

    @property
    def green_axis(self) -> str:
        """Return which axis currently has green: 'NS' or 'EW'."""
        return "NS" if self._phase < 2 else "EW"

    def status_message(self, intersection=None) -> str:
        """وصف مختصر للطور الحالي — intersection مقبول لكن غير مستخدم."""
        phase_names = ["NS green", "NS yellow → EW", "EW green", "EW yellow → NS"]
        total = self._phase_duration(self._phase)
        return (f"Fixed: {phase_names[self._phase]}  "
                f"[{self._phase_timer}/{total} steps]")
