# q_learning_controller.py — متحكم Q-learning الجدولي لإشارات المرور

import random
from typing import Dict, List, Optional, Tuple

from simulation.intersection import Intersection
from simulation.traffic_light import LightState


# ── تصنيف طول الطابور إلى ثلاثة مستويات ──────────────────────────────────────
_LOW_MAX    = 5    # 0–5  → LOW
_MEDIUM_MAX = 12   # 6–12 → MEDIUM  |  13+ → HIGH

LOW    = "LOW"
MEDIUM = "MEDIUM"
HIGH   = "HIGH"

# جميع الـ 9 حالات الممكنة (ns_level, ew_level)
ALL_STATES: List[Tuple[str, str]] = [
    (ns, ew)
    for ns in (LOW, MEDIUM, HIGH)
    for ew in (LOW, MEDIUM, HIGH)
]

# حالات الإشارة لكل محور وكل طور
_AXIS_STATES: Dict[Tuple[str, str], Dict[str, LightState]] = {
    ("NS", "green"):  {"N": LightState.GREEN,  "S": LightState.GREEN,
                       "E": LightState.RED,    "W": LightState.RED},
    ("NS", "yellow"): {"N": LightState.YELLOW, "S": LightState.YELLOW,
                       "E": LightState.RED,    "W": LightState.RED},
    ("EW", "green"):  {"N": LightState.RED,    "S": LightState.RED,
                       "E": LightState.GREEN,  "W": LightState.GREEN},
    ("EW", "yellow"): {"N": LightState.RED,    "S": LightState.RED,
                       "E": LightState.YELLOW, "W": LightState.YELLOW},
}

# الأفعال المطلقة: SET_NS أو SET_EW
ACTIONS: Tuple[str, str] = ("SET_NS", "SET_EW")


class QLearningTrafficController:
    """
    متحكم Q-learning الجدولي لتقاطع رباعي الاتجاهات.

    State space : 9 حالات (3 مستويات NS × 3 مستويات EW)
    Q-table     : 18 إدخالاً — يربط (state, action) بقيمة مقدّرة
    معادلة بيلمان: Q(s,a) ← Q(s,a) + α·[r + γ·max Q(s',a') − Q(s,a)]
    """

    def __init__(
        self,
        min_green:       int   = 5,
        max_green:       int   = 20,
        yellow_duration: int   = 3,
        alpha:           float = 0.1,
        gamma:           float = 0.9,
        epsilon:         float = 0.2,
        training:        bool  = True,
        q_clamp:         bool  = True,
    ) -> None:
        # التحقق من صحة المعاملات
        if min_green < 1 or max_green < 1 or yellow_duration < 1:
            raise ValueError("All duration parameters must be at least 1 timestep.")
        if min_green > max_green:
            raise ValueError("min_green cannot exceed max_green.")
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha (learning rate) must be in (0, 1].")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma (discount factor) must be in [0, 1].")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1].")

        # معاملات التوقيت
        self.min_green       = min_green
        self.max_green       = max_green
        self.yellow_duration = yellow_duration

        # معاملات التعلم
        self.alpha    = alpha
        self.gamma    = gamma
        self.epsilon  = epsilon
        self.training = training
        self.q_clamp  = q_clamp

        # جدول Q — مملوء بالأصفار مبدئياً
        self.q_table: Dict[Tuple, float] = {
            (state, action): 0.0
            for state  in ALL_STATES
            for action in ACTIONS
        }

        # الحالة الداخلية للإشارة
        self._green_axis:   str  = "NS"
        self._target_axis:  str  = "NS"
        self._in_yellow:    bool = False
        self._green_timer:  int  = 0
        self._yellow_timer: int  = 0
        self._initialized:  bool = False

        # متغيرات يقرأها المدرّب والعارض البصري
        self.last_state:                 Optional[Tuple[str, str]] = None
        self.last_action:                Optional[str]             = None
        self.last_explanation:           str                       = "Q-learning: initializing"
        self.last_decision_explanation:  List[str]                 = []
        self.made_notable_decision:      bool                      = False
        self.made_decision_this_step:    bool                      = False

    # ── واجهة عامة — يستدعيها Simulator كل خطوة ──────────────────────────────

    def update(self, intersection: Intersection, current_time: int) -> None:
        """تحديث الإشارة — يُستدعى كل خطوة زمنية."""
        self.made_decision_this_step = False
        self.made_notable_decision   = False

        if not self._initialized:
            self._apply_lights(intersection)
            self._initialized     = True
            self.last_explanation = f"Q-learning: initialized — {self._green_axis} green"
            return

        if self._in_yellow:
            self._handle_yellow(intersection)
        else:
            self._handle_green(intersection)

    def discretize_queue(self, value: int) -> str:
        """تحويل طول الطابور إلى مستوى: LOW / MEDIUM / HIGH."""
        if value <= _LOW_MAX:
            return LOW
        elif value <= _MEDIUM_MAX:
            return MEDIUM
        else:
            return HIGH

    def get_state(self, intersection: Intersection) -> Tuple[str, str]:
        """إرجاع الحالة الحالية (ns_level, ew_level) من أطوال الطوابير الفعلية."""
        ql   = intersection.queue_lengths()
        ns_q = ql["N"] + ql["S"]
        ew_q = ql["E"] + ql["W"]
        return (self.discretize_queue(ns_q), self.discretize_queue(ew_q))

    def get_available_actions(self) -> List[str]:
        """إرجاع قائمة الأفعال المتاحة: ["SET_NS", "SET_EW"]."""
        return list(ACTIONS)

    def get_q_value(self, state: Tuple[str, str], action: str) -> float:
        """إرجاع Q(state, action)، الافتراضي 0.0 للحالات غير المعروفة."""
        return self.q_table.get((state, action), 0.0)

    def choose_action(
        self,
        state:    Tuple[str, str],
        training: Optional[bool] = None,
    ) -> str:
        """اختيار فعل بسياسة epsilon-greedy: استكشاف عشوائي أو استغلال أفضل قيمة."""
        use_training = self.training if training is None else training

        if use_training and random.random() < self.epsilon:
            # استكشاف — فعل عشوائي
            action = random.choice(ACTIONS)
        else:
            # استغلال — أفضل قيمة Q
            q_ns = self.get_q_value(state, "SET_NS")
            q_ew = self.get_q_value(state, "SET_EW")
            if q_ns == q_ew:
                action = random.choice(ACTIONS)
            elif q_ns > q_ew:
                action = "SET_NS"
            else:
                action = "SET_EW"

        return action

    def update_q_value(
        self,
        state:      Tuple[str, str],
        action:     str,
        reward:     float,
        next_state: Tuple[str, str],
    ) -> None:
        """تحديث Q(s,a) بمعادلة بيلمان: Q ← Q + α·[r + γ·maxQ(s') − Q]."""
        current_q   = self.get_q_value(state, action)
        best_next_q = max(self.get_q_value(next_state, a) for a in ACTIONS)

        td_target = reward + self.gamma * best_next_q
        td_error  = td_target - current_q
        new_q     = current_q + self.alpha * td_error

        # تثبيت القيم ضمن [-10, +10] لتجنب الانفجار أو الانهيار
        if self.q_clamp:
            self.q_table[(state, action)] = max(min(new_q, 10.0), -10.0)
        else:
            self.q_table[(state, action)] = new_q

    # ── معالجات الطور الداخلية ────────────────────────────────────────────────

    def _handle_yellow(self, intersection: Intersection) -> None:
        """عدّ تنازلي لمرحلة الأصفر؛ عند الانتهاء يُفعَّل المحور الهدف."""
        self._yellow_timer += 1

        if self._yellow_timer >= self.yellow_duration:
            self._green_axis   = self._target_axis
            self._in_yellow    = False
            self._green_timer  = 0
            self._yellow_timer = 0
            self._apply_lights(intersection)
            self.last_explanation = f"Q-learning: yellow ended — {self._green_axis} now green"

    def _handle_green(self, intersection: Intersection) -> None:
        """تطبيق حدود min/max الخضراء ثم استشارة الوكيل لاتخاذ القرار."""
        self._green_timer += 1

        # لم يُبلغ الحد الأدنى بعد
        if self._green_timer < self.min_green:
            self.last_explanation = (
                f"Q-learning: min green not reached "
                f"[{self._green_timer}/{self.min_green}]")
            return

        # بلوغ الحد الأقصى — تبديل إجباري
        if self._green_timer >= self.max_green:
            other       = "EW" if self._green_axis == "NS" else "NS"
            other_label = "North-South" if other == "NS" else "East-West"
            self.last_explanation = (
                f"Q-learning: max green reached — forcing switch to {other}")
            state   = self.get_state(intersection)
            ql      = intersection.queue_lengths()
            ns_q    = ql["N"] + ql["S"]
            ew_q    = ql["E"] + ql["W"]
            q_ns    = self.get_q_value(state, "SET_NS")
            q_ew    = self.get_q_value(state, "SET_EW")
            ns_cars = f"{ns_q} car" + ("s" if ns_q != 1 else "")
            ew_cars = f"{ew_q} car" + ("s" if ew_q != 1 else "")
            self.last_decision_explanation = [
                "Q DECISION (MAX GREEN)",
                f"Phase limit reached -- switching to {other_label}",
                "",
                f"N-S: {ns_cars}  [{state[0]}]",
                f"E-W: {ew_cars}  [{state[1]}]",
                "",
                f"N-S score: {q_ns:+.2f}",
                f"E-W score: {q_ew:+.2f}",
                f"Timer: {self._green_timer} / {self.max_green}  (limit hit)",
                f"Action: Force switch to {other_label}",
            ]
            self.made_notable_decision = True
            self._start_yellow(intersection, target_axis=other)
            return

        # استشارة الوكيل لاتخاذ قرار
        state  = self.get_state(intersection)
        action = self.choose_action(state)

        # حفظ آخر قرار لحلقة التدريب
        self.last_state              = state
        self.last_action             = action
        self.made_decision_this_step = True

        target_axis = "NS" if action == "SET_NS" else "EW"

        if target_axis == self._green_axis:
            # الإبقاء على المحور الحالي
            self.last_explanation = (
                f"Q-learning: {action} for state {state} — keep {self._green_axis} green "
                f"[{self._green_timer} steps]")
        else:
            # التبديل إلى المحور الآخر
            self.last_explanation = (
                f"Q-learning: {action} for state {state} — switching to {target_axis}")
            ql   = intersection.queue_lengths()
            ns_q = ql["N"] + ql["S"]
            ew_q = ql["E"] + ql["W"]
            q_ns = self.get_q_value(state, "SET_NS")
            q_ew = self.get_q_value(state, "SET_EW")
            self.last_decision_explanation = _build_q_switch_explanation(
                ns_q, ew_q, state, action, target_axis,
                q_ns, q_ew, self._green_timer)
            self.made_notable_decision = True
            self._start_yellow(intersection, target_axis=target_axis)

    def _start_yellow(self, intersection: Intersection, target_axis: str) -> None:
        """بدء طور الأصفر نحو target_axis."""
        self._target_axis = target_axis
        self._in_yellow   = True
        self._apply_lights(intersection)

    def _apply_lights(self, intersection: Intersection) -> None:
        """تطبيق حالات الإشارة الصحيحة على التقاطع."""
        phase  = "yellow" if self._in_yellow else "green"
        states = _AXIS_STATES[(self._green_axis, phase)]
        for direction, state in states.items():
            intersection.lights[direction].set_state(state)

    # ── خصائص وأدوات العرض ────────────────────────────────────────────────────

    @property
    def green_axis(self) -> str:
        """المحور الذي يملك أو سيملك الإشارة الخضراء."""
        return self._green_axis

    def status_message(self, intersection: Intersection = None) -> str:
        """رسالة حالة مختصرة للعارض البصري."""
        if not self._initialized:
            return "Q-learning: initializing"

        if self._in_yellow:
            return (f"Q-learning: yellow → {self._green_axis}  "
                    f"[{self._yellow_timer}/{self.yellow_duration}]")

        if intersection is not None:
            state = self.get_state(intersection)
            q_ns  = self.get_q_value(state, "SET_NS")
            q_ew  = self.get_q_value(state, "SET_EW")
            return (
                f"Q-learning: {self._green_axis} green  "
                f"state={state}  "
                f"Q(NS)={q_ns:.2f}  Q(EW)={q_ew:.2f}"
            )

        return self.last_explanation

    def debug_state(self) -> str:
        """سطر واحد يُظهر الحالة الداخلية — مفيد للسجلات والاختبارات."""
        return (
            f"QLCtrl | green_axis={self._green_axis:<2} | "
            f"green_timer={self._green_timer:2d} | "
            f"in_yellow={self._in_yellow}"
        )

    def print_q_table(self) -> None:
        """طباعة جدول Q بتنسيق مقروء؛ الفعل المفضل في كل حالة مُعلَّم بـ *."""
        header = f"{'State':<20} | {'SET_NS':>8} | {'SET_EW':>8} |"
        print(header)
        print("-" * len(header))
        for ns in (LOW, MEDIUM, HIGH):
            for ew in (LOW, MEDIUM, HIGH):
                state     = (ns, ew)
                q_ns      = self.get_q_value(state, "SET_NS")
                q_ew      = self.get_q_value(state, "SET_EW")
                ns_mark   = " *" if q_ns >= q_ew else "  "
                ew_mark   = " *" if q_ew >  q_ns else "  "
                state_str = f"({ns:<6}, {ew:<6})"
                print(
                    f"{state_str:<20} | {q_ns:>6.2f}{ns_mark} | {q_ew:>6.2f}{ew_mark} |"
                )


def _build_q_switch_explanation(
    ns_q:        int,
    ew_q:        int,
    state:       Tuple[str, str],
    action:      str,
    target_axis: str,
    q_ns:        float,
    q_ew:        float,
    green_timer: int,
) -> List[str]:
    """بناء قائمة نصية تشرح قرار التبديل للعارض البصري."""
    ns_lvl, ew_lvl = state
    target_label   = "North-South" if target_axis == "NS" else "East-West"

    _RANK   = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    ns_rank = _RANK[ns_lvl]
    ew_rank = _RANK[ew_lvl]

    if ns_rank > ew_rank and target_axis == "NS":
        reason = "N-S congestion is higher -- switching to N-S"
    elif ew_rank > ns_rank and target_axis == "EW":
        reason = "E-W congestion is higher -- switching to E-W"
    elif q_ns > q_ew and target_axis == "NS":
        reason = "N-S learned value is higher -- choosing N-S"
    elif q_ew > q_ns and target_axis == "EW":
        reason = "E-W learned value is higher -- choosing E-W"
    else:
        reason = f"Switching to {target_label}"

    ns_cars = f"{ns_q} car" + ("s" if ns_q != 1 else "")
    ew_cars = f"{ew_q} car" + ("s" if ew_q != 1 else "")
    ns_mark = "  [preferred]" if q_ns >= q_ew else ""
    ew_mark = "  [preferred]" if q_ew >  q_ns else ""

    return [
        "Q DECISION",
        reason,
        "",
        f"N-S: {ns_cars}  [{ns_lvl}]",
        f"E-W: {ew_cars}  [{ew_lvl}]",
        "",
        f"N-S score: {q_ns:+.2f}{ns_mark}",
        f"E-W score: {q_ew:+.2f}{ew_mark}",
        f"Action: Switch to {target_label}",
    ]
