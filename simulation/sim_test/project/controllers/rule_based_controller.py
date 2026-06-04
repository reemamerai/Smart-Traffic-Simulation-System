# مُتحكم ذكي بالطابور: يمدّ الأخضر نحو المحور الأكثر ازدحاماً، نفس واجهة FixedController.

from typing import List

from simulation.intersection import Intersection
from simulation.traffic_light import LightState


# جدول حالات الإشارة: (green_axis, phase) → حالة كل اتجاه
_AXIS_STATES = {
    ("NS", "green"):  {"N": LightState.GREEN,  "S": LightState.GREEN,
                       "E": LightState.RED,    "W": LightState.RED},
    ("NS", "yellow"): {"N": LightState.YELLOW, "S": LightState.YELLOW,
                       "E": LightState.RED,    "W": LightState.RED},
    ("EW", "green"):  {"N": LightState.RED,    "S": LightState.RED,
                       "E": LightState.GREEN,  "W": LightState.GREEN},
    ("EW", "yellow"): {"N": LightState.RED,    "S": LightState.RED,
                       "E": LightState.YELLOW, "W": LightState.YELLOW},
}


class RuleBasedSmartController:
    """مُتحكم بقواعد للإشارة: min_green → max_green → فارق الطابور → استمرار."""

    def __init__(
        self,
        min_green: int = 6,
        max_green: int = 18,
        yellow_duration: int = 3,
        switch_threshold: int = 3,
    ) -> None:
        if min_green < 1 or max_green < 1 or yellow_duration < 1:
            raise ValueError("All duration parameters must be at least 1 timestep.")
        if min_green > max_green:
            raise ValueError("min_green cannot be greater than max_green.")

        self.min_green = min_green
        self.max_green = max_green
        self.yellow_duration = yellow_duration
        self.switch_threshold = switch_threshold

        self._green_axis: str = "NS"
        self._in_yellow: bool = False
        self._green_timer: int = 0
        self._yellow_timer: int = 0
        self._initialized: bool = False

        # قراءة المُرئي: تفسير كل خطوة + آخر قرار بارز + علامة القرار
        self.last_explanation: List[str] = []
        self.last_decision_explanation: List[str] = []
        self.made_notable_decision: bool = False

    def update(self, intersection: Intersection, current_time: int) -> None:
        """Evaluate traffic and update lights if needed. Called each timestep by Simulator."""
        if not self._initialized:
            self._apply_lights(intersection)
            self._initialized = True
            return

        if self._in_yellow:
            self._handle_yellow(intersection)
        else:
            self._handle_green(intersection)

    def _handle_yellow(self, intersection: Intersection) -> None:
        """عدّ تنازلي لطور الأصفر؛ عند انتهائه يقلب المحور ويشغّل الأخضر."""
        self._yellow_timer += 1

        if self._yellow_timer >= self.yellow_duration:
            self._green_axis = "EW" if self._green_axis == "NS" else "NS"
            self._in_yellow = False
            self._green_timer = 0
            self._yellow_timer = 0
            self._apply_lights(intersection)

        self._update_explanation(intersection)

    def _handle_green(self, intersection: Intersection) -> None:
        """Decide whether to keep or end the green phase; begin yellow on switch."""
        self._green_timer += 1

        ql       = intersection.queue_lengths()
        ns_q     = ql["N"] + ql["S"]
        ew_q     = ql["E"] + ql["W"]
        other_ax = "EW" if self._green_axis == "NS" else "NS"
        cur_q    = ns_q if self._green_axis == "NS" else ew_q
        other_q  = ew_q if self._green_axis == "NS" else ns_q
        diff     = other_q - cur_q

        if self._should_switch(intersection):
            self.last_decision_explanation = _build_rule_switch_explanation(
                ns_q, ew_q, other_ax, diff,
                self._green_timer, self.max_green, self.switch_threshold)
            self.made_notable_decision = True
            self._in_yellow = True
            self._apply_lights(intersection)

        self._update_explanation(intersection)

    def _should_switch(self, intersection: Intersection) -> bool:
        """Return True if the green phase should end this timestep."""
        if self._green_timer < self.min_green:   # القاعدة 1: الحد الأدنى
            return False

        if self._green_timer >= self.max_green:  # القاعدة 2: الحد الأقصى
            return True

        # القاعدة 3: فارق الطابور
        ql = intersection.queue_lengths()
        ns_queue = ql["N"] + ql["S"]
        ew_queue = ql["E"] + ql["W"]

        current_queue = ns_queue if self._green_axis == "NS" else ew_queue
        other_queue   = ew_queue if self._green_axis == "NS" else ns_queue

        return (other_queue - current_queue) >= self.switch_threshold

    def _apply_lights(self, intersection: Intersection) -> None:
        """Push the correct LightStates to the intersection for the current phase."""
        phase = "yellow" if self._in_yellow else "green"
        states = _AXIS_STATES[(self._green_axis, phase)]
        for direction, state in states.items():
            intersection.lights[direction].set_state(state)

    def _update_explanation(self, intersection: Intersection) -> None:
        """تحديث last_explanation بوصف القرار الحالي — تُقرأ من المُرئي كل إطار."""
        ql       = intersection.queue_lengths()
        ns_q     = ql["N"] + ql["S"]
        ew_q     = ql["E"] + ql["W"]
        other_ax = "EW" if self._green_axis == "NS" else "NS"
        cur_q    = ns_q if self._green_axis == "NS" else ew_q
        other_q  = ew_q if self._green_axis == "NS" else ns_q

        if self._in_yellow:
            remaining = max(0, self.yellow_duration - self._yellow_timer)
            self.last_explanation = [
                f"YELLOW: {self._green_axis} -> {other_ax}",
                f"{remaining} step(s) remaining",
            ]
        elif self._green_timer < self.min_green:
            self.last_explanation = [
                f"NS queue = {ns_q}",
                f"EW queue = {ew_q}",
                f"Threshold = {self.switch_threshold}",
                f"Timer: {self._green_timer} / {self.min_green}",
                f"Rule: minimum green not reached",
                f"Action: HOLD {self._green_axis} GREEN",
            ]
        elif self._green_timer >= self.max_green:
            self.last_explanation = [
                f"NS queue = {ns_q}",
                f"EW queue = {ew_q}",
                f"Timer: {self._green_timer} / {self.max_green} (MAX)",
                f"Rule: maximum green exceeded",
                f"Action: FORCE SWITCH to {other_ax}",
            ]
        elif (other_q - cur_q) >= self.switch_threshold:
            diff = other_q - cur_q
            self.last_explanation = [
                f"NS queue = {ns_q}",
                f"EW queue = {ew_q}",
                f"Threshold = {self.switch_threshold}",
                f"Diff ({other_ax} - {self._green_axis}) = {diff}",
                f"Condition: {diff} >= {self.switch_threshold}  -> TRUE",
                f"Action: SWITCH TO {other_ax}",
            ]
        else:
            diff = other_q - cur_q
            self.last_explanation = [
                f"NS queue = {ns_q}",
                f"EW queue = {ew_q}",
                f"Threshold = {self.switch_threshold}",
                f"Diff ({other_ax} - {self._green_axis}) = {diff}",
                f"Condition: {diff} >= {self.switch_threshold}  -> FALSE",
                f"Action: KEEP {self._green_axis} GREEN",
            ]

    @property
    def green_axis(self) -> str:
        """Return which axis currently has green: 'NS' or 'EW'."""
        return self._green_axis

    def status_message(self, intersection=None) -> str:
        """One-line status for the visualiser; includes live queue data if intersection given."""
        if not self._initialized:
            return f"Smart: initializing ({self._green_axis} green)"

        if self._in_yellow:
            other = "EW" if self._green_axis == "NS" else "NS"
            return (f"Yellow: {self._green_axis} → {other}  "
                    f"[{self._yellow_timer}/{self.yellow_duration}]")

        if intersection is None:
            return self.debug_state()

        ql        = intersection.queue_lengths()
        ns        = ql["N"] + ql["S"]
        ew        = ql["E"] + ql["W"]
        cur_q     = ns if self._green_axis == "NS" else ew
        other_q   = ew if self._green_axis == "NS" else ns
        other_ax  = "EW" if self._green_axis == "NS" else "NS"

        if self._green_timer < self.min_green:
            return (f"Smart: {self._green_axis} green — min not reached  "
                    f"[{self._green_timer}/{self.min_green}]")

        if self._green_timer >= self.max_green:
            return f"Smart: max time — switching to {other_ax}"

        if other_q - cur_q >= self.switch_threshold:
            return (f"Smart: switching to {other_ax}  "
                    f"({other_ax}={other_q} vs {self._green_axis}={cur_q})")

        return (f"Smart: keeping {self._green_axis} green  "
                f"({self._green_axis}={cur_q}, {other_ax}={other_q})")

    def debug_state(self) -> str:
        """Compact one-liner showing internal state. Useful for logs and tests."""
        return (
            f"SmartCtrl | green_axis={self._green_axis:<2} | "
            f"green_timer={self._green_timer:2d} | "
            f"in_yellow={self._in_yellow}"
        )


def _build_rule_switch_explanation(
    ns_q:             int,
    ew_q:             int,
    other_ax:         str,
    diff:             int,
    green_timer:      int,
    max_green:        int,
    switch_threshold: int,
) -> List[str]:
    """Build a plain-English explanation list for a SWITCH decision."""
    ns_txt = f"{ns_q} car" + ("s" if ns_q != 1 else "")
    ew_txt = f"{ew_q} car" + ("s" if ew_q != 1 else "")

    if green_timer >= max_green:
        return [
            "RULE DECISION",
            f"NS = {ns_txt}",
            f"EW = {ew_txt}",
            f"Timer: {green_timer} / {max_green}  (MAX REACHED)",
            "Rule: maximum green exceeded",
            f"Action: FORCE SWITCH to {other_ax}",
        ]
    else:
        cur_ax = "EW" if other_ax == "NS" else "NS"
        return [
            "RULE DECISION",
            f"NS = {ns_txt}",
            f"EW = {ew_txt}",
            f"Threshold = {switch_threshold}",
            f"Diff ({other_ax} - {cur_ax}) = {diff}",
            f"Condition: {diff} >= {switch_threshold}  ->  TRUE",
            f"Action: SWITCH TO {other_ax}",
        ]
