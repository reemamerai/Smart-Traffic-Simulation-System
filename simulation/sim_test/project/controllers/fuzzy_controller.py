# مُتحكم ضبابي: دوال عضوية شبه منحرفة/مثلثية، استنتاج Mamdani على كل القواعد، تفكيك بالمركز الثقلي.

from typing import Dict, List

from simulation.intersection import Intersection
from simulation.traffic_light import LightState

# جدول حالات الإشارة لكل محور وكل طور
_AXIS_STATES: dict = {
    ("NS", "green"):  {"N": LightState.GREEN,  "S": LightState.GREEN,
                       "E": LightState.RED,    "W": LightState.RED},
    ("NS", "yellow"): {"N": LightState.YELLOW, "S": LightState.YELLOW,
                       "E": LightState.RED,    "W": LightState.RED},
    ("EW", "green"):  {"N": LightState.RED,    "S": LightState.RED,
                       "E": LightState.GREEN,  "W": LightState.GREEN},
    ("EW", "yellow"): {"N": LightState.RED,    "S": LightState.RED,
                       "E": LightState.YELLOW, "W": LightState.YELLOW},
}

LOW    = "LOW"
MEDIUM = "MEDIUM"
HIGH   = "HIGH"


def trapezoidal(x: float, a: float, b: float, c: float, d: float) -> float:
    """دالة عضوية شبه منحرفة على [a,d]: تصاعد a→b، قمة ثابتة [b,c]، تنازل c→d."""
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a) if b > a else 0.0
    # x > c
    return (d - x) / (d - c) if d > c else 0.0


def triangular(x: float, a: float, b: float, c: float) -> float:
    """دالة عضوية مثلثية على [a,c]: تصاعد a→b، قمة 1 عند b، تنازل b→c."""
    if x <= a or x >= c:
        return 0.0
    if x < b:
        return (x - a) / (b - a)
    if x > b:
        return (c - x) / (c - b)
    return 1.0  # x == b exactly


def fuzzify_queue(x: float) -> Dict[str, float]:
    """تحويل طول الطابور إلى درجات عضوية (LOW/MEDIUM/HIGH) على مدى [0,15]."""
    x = max(0.0, min(float(x), 15.0))  # clamp to universe of discourse
    return {
        LOW:    trapezoidal(x, 0.0, 0.0,  3.0,  6.0),
        MEDIUM: triangular( x, 3.0, 6.0,  9.0),
        HIGH:   trapezoidal(x, 6.0, 9.0, 15.0, 15.0),
    }


def infer_fraction(
    current_memberships: Dict[str, float],
    other_memberships:   Dict[str, float],
    rule_table:          Dict,
) -> float:
    """استنتاج Mamdani + تفكيك بالمتوسط الموزون؛ يُعيد 1.0 إن لم تنشط أي قاعدة."""
    weighted_sum = 0.0
    total_weight = 0.0
    for (cur_label, oth_label), fraction in rule_table.items():
        activation = min(current_memberships[cur_label], other_memberships[oth_label])
        if activation > 0.0:
            weighted_sum += activation * fraction
            total_weight += activation
    return weighted_sum / total_weight if total_weight > 0.0 else 1.0


def _dominant_label(memberships: Dict[str, float]) -> str:
    """تُعيد التسمية الضبابية ذات أعلى درجة عضوية — للعرض فقط، لا تؤثر في الاستنتاج."""
    return max(memberships, key=memberships.__getitem__)


def get_membership(value: int) -> str:
    """تسمية الهيمنة لطول طابور معطى — متوافقة مع استيرادات قديمة، لا تؤثر في القرار."""
    return _dominant_label(fuzzify_queue(value))


class FuzzyLogicTrafficController:
    """مُتحكم ضبابي بإشارة 4-اتجاهات: عضوية مستمرة → استنتاج كل القواعد → تفكيك → مدة الخضراء."""

    # (current_label, other_label) → fraction of max_green; >1 مدّ، =1 عادي، <1 تقليص
    _RULE_TABLE: dict = {
        (HIGH,   LOW):    1.4,   # current heavy, other idle → مدّ
        (HIGH,   MEDIUM): 1.1,   # current leads → مدّ خفيف
        (HIGH,   HIGH):   1.0,   # متوازن → افتراضي
        (MEDIUM, LOW):    1.0,   # معتدل، الآخر هادئ → افتراضي
        (MEDIUM, MEDIUM): 1.0,   # متوازن → افتراضي
        (MEDIUM, HIGH):   0.7,   # other building → switch sooner
        (LOW,    LOW):    0.8,   # كلاهما هادئ → أقصر قليلاً
        (LOW,    MEDIUM): 0.6,   # other moderate → switch soon
        (LOW,    HIGH):   0.4,   # other urgent → switch ASAP
    }

    # الحد الأقصى المطلق: effective_max لن يتجاوز max_green × هذا المعامل
    _MAX_EXTENSION_FACTOR: float = 1.5

    def __init__(
        self,
        min_green: int = 5,
        max_green: int = 20,
        yellow_duration: int = 3,
        verbose: bool = True,
    ) -> None:
        if min_green < 1 or max_green < 1 or yellow_duration < 1:
            raise ValueError("All duration parameters must be at least 1 timestep.")
        if min_green > max_green:
            raise ValueError("min_green cannot exceed max_green.")

        self.min_green       = min_green
        self.max_green       = max_green
        self.yellow_duration = yellow_duration
        self.verbose         = verbose

        self._green_axis:   str  = "NS"
        self._in_yellow:    bool = False
        self._green_timer:  int  = 0
        self._yellow_timer: int  = 0
        self._initialized:  bool = False
        self._last_reason:  str  = "initializing"

        # Explanation for the most recent notable decision (read by visualiser).
        self.last_decision_explanation: List[str] = []
        # Set True for one step on a switch/extend decision; visualiser reads and clears it.
        self.made_notable_decision: bool = False

    def update(self, intersection: Intersection, current_time: int) -> None:
        """Evaluate traffic and update lights if needed. Called each timestep by Simulator."""
        if not self._initialized:
            self._apply_lights(intersection)
            self._initialized = True
            self._last_reason = f"Fuzzy: initialized -- {self._green_axis} green"
            return

        if self._in_yellow:
            self._handle_yellow(intersection)
        else:
            self._handle_green(intersection)

    def _handle_yellow(self, intersection: Intersection) -> None:
        """عدّ تنازلي لطور الأصفر؛ عند انتهائه يقلب المحور ويشغّل الأخضر."""
        self._yellow_timer += 1

        if self._yellow_timer >= self.yellow_duration:
            self._green_axis   = "EW" if self._green_axis == "NS" else "NS"
            self._in_yellow    = False
            self._green_timer  = 0
            self._yellow_timer = 0
            self._apply_lights(intersection)
            self._last_reason  = f"Fuzzy: yellow ended -> {self._green_axis} now green"

    def _handle_green(self, intersection: Intersection) -> None:
        """ضبابية كاملة كل خطوة: تضبيب → استنتاج → تفكيك → effective_max → قرار الاستمرار أو التحويل."""
        self._green_timer += 1

        ql       = intersection.queue_lengths()
        ns_total = ql["N"] + ql["S"]
        ew_total = ql["E"] + ql["W"]

        ns_memberships = fuzzify_queue(ns_total)
        ew_memberships = fuzzify_queue(ew_total)

        ns_level = _dominant_label(ns_memberships)
        ew_level = _dominant_label(ew_memberships)

        if self._green_axis == "NS":
            current_memberships = ns_memberships
            other_memberships   = ew_memberships
            current_level       = ns_level
            other_level         = ew_level
            current_total       = ns_total
            other_total         = ew_total
            other_axis          = "EW"
        else:
            current_memberships = ew_memberships
            other_memberships   = ns_memberships
            current_level       = ew_level
            other_level         = ns_level
            current_total       = ew_total
            other_total         = ns_total
            other_axis          = "NS"

        # Enforce minimum green before any inference
        if self._green_timer < self.min_green:
            self._last_reason = (
                f"Fuzzy: NS={ns_level}({ns_total}), EW={ew_level}({ew_total}) "
                f"-- min not reached [{self._green_timer}/{self.min_green}]"
            )
            if self.verbose:
                print(self._last_reason)
            return

        fraction      = infer_fraction(current_memberships, other_memberships, self._RULE_TABLE)
        effective_max = int(self.max_green * fraction)

        # Clamp: at least min_green, never beyond the absolute ceiling
        absolute_ceiling = int(self.max_green * self._MAX_EXTENSION_FACTOR)
        effective_max    = max(effective_max, self.min_green)
        effective_max    = min(effective_max, absolute_ceiling)

        if self._green_timer >= effective_max:
            action = _describe_switch(current_level, other_level)
            self._last_reason = (
                f"Fuzzy: NS={ns_level}({ns_total}), EW={ew_level}({ew_total}) "
                f"-- fraction={fraction:.2f} -- {action} -> switching to {other_axis} "
                f"[timer={self._green_timer}, effective_max={effective_max}]"
            )
            self.last_decision_explanation = _build_fuzzy_switch_explanation(
                ns_total, ew_total, ns_level, ew_level,
                current_level, other_level, other_axis, effective_max, fraction)
            self.made_notable_decision = True
            if self.verbose:
                print(self._last_reason)
            self._start_yellow(intersection)
        else:
            action = _describe_keep(current_level, other_level)
            self._last_reason = (
                f"Fuzzy: NS={ns_level}({ns_total}), EW={ew_level}({ew_total}) "
                f"-- fraction={fraction:.2f} -- {action} [{self._green_timer}/{effective_max}]"
            )
            # EXTEND: يُطلق مرة واحدة عند تجاوز max_green مع fraction > 1.0
            if self._green_timer == self.max_green and fraction > 1.0:
                self.last_decision_explanation = _build_fuzzy_extend_explanation(
                    ns_total, ew_total, ns_level, ew_level,
                    self._green_axis, current_level, other_level, effective_max,
                    self.max_green, fraction)
                self.made_notable_decision = True
            if self.verbose:
                print(self._last_reason)

    def _start_yellow(self, intersection: Intersection) -> None:
        """Begin the yellow transition for the current axis."""
        self._in_yellow = True
        self._apply_lights(intersection)

    def _apply_lights(self, intersection: Intersection) -> None:
        """Push the correct LightStates to the intersection for the current phase."""
        phase  = "yellow" if self._in_yellow else "green"
        states = _AXIS_STATES[(self._green_axis, phase)]
        for direction, state in states.items():
            intersection.lights[direction].set_state(state)

    @property
    def green_axis(self) -> str:
        """Return which axis currently has green: 'NS' or 'EW'."""
        return self._green_axis

    def status_message(self, intersection: Intersection = None) -> str:
        """One-line status for the visualiser; uses live data if intersection given."""
        if not self._initialized:
            return "Fuzzy: initializing"

        if self._in_yellow:
            other = "EW" if self._green_axis == "NS" else "NS"
            return (f"Fuzzy: Yellow {self._green_axis} -> {other}  "
                    f"[{self._yellow_timer}/{self.yellow_duration}]")

        if intersection is None:
            return self._last_reason

        ql     = intersection.queue_lengths()
        ns     = ql["N"] + ql["S"]
        ew     = ql["E"] + ql["W"]
        ns_lvl = _dominant_label(fuzzify_queue(ns))
        ew_lvl = _dominant_label(fuzzify_queue(ew))
        return (
            f"Fuzzy: NS={ns_lvl}({ns}) EW={ew_lvl}({ew})  "
            f"{self._green_axis} green [{self._green_timer} steps]"
        )

    def debug_state(self) -> str:
        """Compact one-liner showing internal state. Useful for logs and tests."""
        return (
            f"FuzzyCtrl | green_axis={self._green_axis:<2} | "
            f"green_timer={self._green_timer:2d} | "
            f"in_yellow={self._in_yellow}"
        )


def _describe_switch(current: str, other: str) -> str:
    """Return a short phrase explaining WHY a switch is happening."""
    if current == LOW and other == HIGH:
        return "other axis urgent, current nearly empty"
    if current == LOW and other == MEDIUM:
        return "other axis building up, current idle"
    if current == MEDIUM and other == HIGH:
        return "other axis heavy, switching for relief"
    if current == HIGH and other == HIGH:
        return "both HIGH -- alternating to stay fair"
    return "effective max reached"


def _describe_keep(current: str, other: str) -> str:
    """Return a short phrase explaining WHY the current green is being kept."""
    if current == HIGH and other == LOW:
        return "extending current -- heavy demand, other axis idle"
    if current == HIGH and other == MEDIUM:
        return "slight extension -- current demand leads"
    if current == HIGH and other == HIGH:
        return "both HIGH -- holding current until normal max"
    if current == MEDIUM and other == MEDIUM:
        return "both MEDIUM -- keeping current"
    if current == MEDIUM and other == LOW:
        return "moderate current, idle other -- holding"
    if current == LOW and other == LOW:
        return "both LOW -- holding briefly for fairness"
    return "keeping current"


def _build_fuzzy_switch_explanation(
    ns_total:      int,
    ew_total:      int,
    ns_level:      str,
    ew_level:      str,
    current_level: str,
    other_level:   str,
    other_axis:    str,
    effective_max: int,
    fraction:      float,
) -> List[str]:
    """Build a plain-English explanation list for a SWITCH decision."""
    ns_txt = f"{ns_total} car" + ("s" if ns_total != 1 else "")
    ew_txt = f"{ew_total} car" + ("s" if ew_total != 1 else "")
    return [
        "FUZZY DECISION",
        f"NS = {ns_level}  ({ns_txt})",
        f"EW = {ew_level}  ({ew_txt})",
        f"Fuzzy fraction: {fraction:.2f}  (all rules aggregated)",
        f"Effective max: {effective_max} steps reached",
        f"Action: SWITCH TO {other_axis}",
    ]


def _build_fuzzy_extend_explanation(
    ns_total:      int,
    ew_total:      int,
    ns_level:      str,
    ew_level:      str,
    green_axis:    str,
    current_level: str,
    other_level:   str,
    effective_max: int,
    max_green:     int,
    fraction:      float,
) -> List[str]:
    """Build a plain-English explanation list for an EXTEND decision (fraction > 1.0)."""
    ns_txt = f"{ns_total} car" + ("s" if ns_total != 1 else "")
    ew_txt = f"{ew_total} car" + ("s" if ew_total != 1 else "")
    return [
        "FUZZY DECISION",
        f"NS = {ns_level}  ({ns_txt})",
        f"EW = {ew_level}  ({ew_txt})",
        f"Fuzzy fraction: {fraction:.2f}  (all rules aggregated)",
        f"Normal max: {max_green}  ->  Effective max: {effective_max}",
        f"Action: EXTEND {green_axis} GREEN",
    ]
