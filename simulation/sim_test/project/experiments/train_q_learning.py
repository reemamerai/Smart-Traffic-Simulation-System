# train_q_learning.py — تدريب متحكم Q-learning وحفظ جدول Q
# تشغيل: python -m experiments.train_q_learning

import json
import math
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

# إضافة مسار المشروع لدعم التشغيل المباشر والنسبي
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from simulation.generator import CarGenerator
from simulation.intersection import Intersection
from simulation.metrics import Metrics
from simulation.simulator import Simulator
from controllers.q_learning_controller import QLearningTrafficController


# ===========================================================================
# إعدادات التدريب
# ===========================================================================

N_EPISODES        = 10000  # عدد حلقات التدريب
STEPS_PER_EPISODE = 200    # خطوات لكل حلقة
BASE_SEED         = 100    # البذرة الأساسية — كل حلقة تستخدم BASE_SEED + index

MIN_GREEN       = 5
MAX_GREEN       = 20
YELLOW_DURATION = 3

ALPHA = 0.1   # معدل التعلم
GAMMA = 0.9   # معامل  المستقبل الخصم

# انحلال epsilon أسّي: استكشاف عالٍ مبكراً → استغلال خالص متأخراً.
# epsilon(ep) = EPSILON_END + (EPSILON_START - EPSILON_END) × exp(−rate × ep)
#
# معدل 0.001 مختار ليحافظ على ε > 0.1 حتى الحلقة ~2800 من أصل 10000:
#   0.003  → ε ≈ 0.1 عند الحلقة  ~950
#   0.0015 → ε ≈ 0.1 عند الحلقة ~1900
#   0.001  → ε ≈ 0.1 عند الحلقة ~2800  ← معدلنا المختار
EPSILON_START      = 0.9
EPSILON_END        = 0.05
EPSILON_DECAY_RATE = 0.001

LOG_INTERVAL = 500   # طباعة سجل كل N حلقة
Q_TABLE_PATH = os.path.join(os.path.dirname(__file__), "q_table.json")


# ===========================================================================
# سيناريوهات التدريب والتقييم
# ===========================================================================

# 4 سيناريوهات تضمن زيارة جميع الـ 9 حالات (ns_level, ew_level)
TRAINING_SCENARIOS: Dict[str, Dict[str, float]] = {
    "balanced":    {"N": 0.3, "S": 0.3, "E": 0.3, "W": 0.3},
    "heavy_EW":    {"N": 0.1, "S": 0.1, "E": 0.5, "W": 0.5},
    "heavy_NS":    {"N": 0.5, "S": 0.5, "E": 0.1, "W": 0.1},
    "low_traffic": {"N": 0.1, "S": 0.1, "E": 0.1, "W": 0.1},
}

# السيناريوهات المستخدمة في تقرير التقييم النهائي
EVAL_SCENARIOS: Dict[str, Dict[str, float]] = {
    "balanced":    TRAINING_SCENARIOS["balanced"],
    "heavy_EW":    TRAINING_SCENARIOS["heavy_EW"],
    "heavy_NS":    TRAINING_SCENARIOS["heavy_NS"],
}


# ===========================================================================
# حفظ وتحميل جدول Q
# ===========================================================================

def save_q_table(controller: QLearningTrafficController, path: str) -> None:
    """حفظ جدول Q إلى JSON بمفاتيح نصية بصيغة "NS,EW,ACTION"."""
    serialized: Dict[str, float] = {
        f"{state[0]},{state[1]},{action}": round(value, 6)
        for (state, action), value in controller.q_table.items()
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serialized, f, indent=2)

    print(f"\n[Saved] Q-table written to: {path}")


def load_q_table(controller: QLearningTrafficController, path: str) -> None:
    """تحميل جدول Q من JSON إلى المتحكم."""
    with open(path, "r", encoding="utf-8") as f:
        serialized: Dict[str, float] = json.load(f)

    controller.q_table.clear()
    for key, value in serialized.items():
        parts  = key.split(",")
        state  = (parts[0], parts[1])   # ("HIGH", "LOW")
        action = parts[2]               # "SET_NS" or "SET_EW"
        controller.q_table[(state, action)] = value

    print(f"[Loaded] Q-table loaded from: {path}")


# ===========================================================================
# دوال المكافأة
# ===========================================================================

# ── الخيار 1: مكافأة أساسية ───────────────────────────────────────────────
def _reward_basic(intersection: Intersection, cars_passed_delta: int) -> float:
    """
    مكافأة أساسية بسيطة — نطاق: [-1, +1] لكل خطوة.

    queue_penalty : -min(q, 20) / 20        ∈ [-1,  0]
    throughput    :  cars_passed / 2         ∈ [ 0, +1]

    ميزة: نطاق محدود يمنع انفجار قيم Q.
    قيد : لا يميّز أي محور مزدحم.
    """
    total_queue   = intersection.total_waiting()
    queue_penalty = -min(total_queue, 20) / 20.0   # ∈ [-1, 0]
    throughput    = cars_passed_delta / 2.0         # ∈ [0, +1]
    return queue_penalty + throughput


# ── الخيار 2: مكافأة متوازنة ★ الموصى بها ★ ─────────────────────────────
def _reward_balanced(intersection: Intersection, cars_passed_delta: int) -> float:
    """
    مكافأة متوازنة ★ الموصى بها ★ — نطاق: [-1.25, +1] لكل خطوة.

    queue_penalty    : -min(q, 20) / 20              ∈ [-1,    0]
    throughput       :  min(passed, 3) / 3           ∈ [ 0,   +1]
    fairness_penalty : -0.25 × |NS−EW| / total       ∈ [-0.25, 0]

    حد fairness يُعلّم الوكيل التبديل للمحور المهمل قبل تراكم الطابور.
    النطاق الصغير يضمن استقرار تحديثات بيلمان وعدم انفجار قيم Q.
    """
    total_queue = intersection.total_waiting()
    ql          = intersection.queue_lengths()

    queue_penalty = -min(total_queue, 20) / 20.0          # ∈ [-1, 0]
    throughput    = min(cars_passed_delta, 3) / 3.0       # ∈ [0, +1]

    ns_queue         = ql["N"] + ql["S"]
    ew_queue         = ql["E"] + ql["W"]
    imbalance        = abs(ns_queue - ew_queue) / max(total_queue, 1)  # ∈ [0, 1]
    fairness_penalty = -0.25 * imbalance                               # ∈ [-0.25, 0]

    return queue_penalty + throughput + fairness_penalty


# ── الخيار 3: مكافأة متقدمة (ضغط لوغاريتمي) ─────────────────────────────
_LOG_SCALE = math.log(21.0)   # log(1 + 20) — ثابت التطبيع

def _reward_advanced(intersection: Intersection, cars_passed_delta: int) -> float:
    """
    مكافأة متقدمة بضغط لوغاريتمي — نطاق: [-1.25, +1] لكل خطوة.

    queue_penalty    : -log(1 + min(q, 20)) / log(21)    ∈ [-1,    0]
    throughput       :  min(passed, 3) / 3               ∈ [ 0,   +1]
    fairness_penalty :  نفس المتوازنة                    ∈ [-0.25, 0]

    قيم الضغط اللوغاريتمي:
        q =  0 → 0.0  |  q =  5 → −0.41  |  q = 10 → −0.63  |  q = 20 → −1.0

    مناسبة للسيناريوهات الكثيفة — العقوبة الخطية تُبالغ في السلبية عند q > 10.
    """
    total_queue = intersection.total_waiting()
    ql          = intersection.queue_lengths()

    queue_penalty = -math.log(1.0 + min(total_queue, 20)) / _LOG_SCALE  # ∈ [-1, 0]
    throughput    = min(cars_passed_delta, 3) / 3.0                     # ∈ [0, +1]

    ns_queue         = ql["N"] + ql["S"]
    ew_queue         = ql["E"] + ql["W"]
    imbalance        = abs(ns_queue - ew_queue) / max(total_queue, 1)
    fairness_penalty = -0.25 * imbalance                                 # ∈ [-0.25, 0]

    return queue_penalty + throughput + fairness_penalty


# دالة المكافأة النشطة — عدّل الاستدعاء أدناه للتبديل بين الاستراتيجيات:
#   _reward_basic      بسيطة، نطاق [-1, +1]
#   _reward_balanced   موصى بها ★
#   _reward_advanced   ضغط لوغاريتمي للسيناريوهات الكثيفة
def compute_reward(
    intersection:      Intersection,
    cars_passed_delta: int,
) -> float:
    return _reward_balanced(intersection, cars_passed_delta)


# ===========================================================================
# جدولة epsilon وتشغيل الحلقات
# ===========================================================================

def epsilon_for_episode(episode: int) -> float:
    """إرجاع قيمة epsilon للحلقة المعطاة بانحلال أسّي."""
    return EPSILON_END + (EPSILON_START - EPSILON_END) * math.exp(
        -EPSILON_DECAY_RATE * episode
    )


def run_episode(
    controller:    QLearningTrafficController,
    arrival_rates: Dict[str, float],
    seed:          int,
    steps:         int,
    update_table:  bool = True,
    reward_fn      = None,   # callable(Intersection, int) -> float; None → compute_reward
) -> Tuple[float, Metrics]:
    """تشغيل حلقة واحدة وإرجاع (total_reward, metrics)."""
    intersection = Intersection()
    generator    = CarGenerator(arrival_rates=arrival_rates, seed=seed)
    metrics      = Metrics()
    sim          = Simulator(
        intersection=intersection,
        generator=generator,
        controller=controller,
        metrics=metrics,
    )

    _reward      = reward_fn if reward_fn is not None else compute_reward
    total_reward = 0.0
    prev_passed  = 0

    for _ in range(steps):
        sim.step()

        curr_passed       = metrics.total_passed
        cars_passed_delta = curr_passed - prev_passed
        prev_passed       = curr_passed

        reward       = _reward(intersection, cars_passed_delta)
        total_reward += reward

        if update_table and controller.made_decision_this_step:
            next_state = controller.get_state(intersection)
            controller.update_q_value(
                state      = controller.last_state,
                action     = controller.last_action,
                reward     = reward,
                next_state = next_state,
            )

    return total_reward, metrics


# ===========================================================================
# التدريب والتقييم
# ===========================================================================

def train() -> QLearningTrafficController:
    """تدريب الوكيل عبر N_EPISODES حلقة وإرجاع المتحكم المُدرَّب."""
    scenario_names = list(TRAINING_SCENARIOS.keys())
    rng = random.Random(BASE_SEED)   # RNG منفصل لضمان تكرارية اختيار السيناريو

    print("=" * 64)
    print("  Q-LEARNING TRAFFIC CONTROLLER — TRAINING")
    print("=" * 64)
    print(f"  Episodes        : {N_EPISODES}")
    print(f"  Steps/episode   : {STEPS_PER_EPISODE}")
    print(f"  Scenarios       : {scenario_names}")
    print(f"  alpha           : {ALPHA}")
    print(f"  gamma           : {GAMMA}")
    print(f"  epsilon start   : {EPSILON_START}  →  end: {EPSILON_END}")
    print(f"  decay rate      : {EPSILON_DECAY_RATE}  (exponential)")
    print(f"  Reward strategy : BALANCED")
    print("=" * 64)

    controller = QLearningTrafficController(
        min_green       = MIN_GREEN,
        max_green       = MAX_GREEN,
        yellow_duration = YELLOW_DURATION,
        alpha           = ALPHA,
        gamma           = GAMMA,
        epsilon         = EPSILON_START,
        training        = True,
    )

    reward_history: List[float] = []

    for episode in range(N_EPISODES):
        controller.epsilon = epsilon_for_episode(episode)
        scenario_name  = rng.choice(scenario_names)
        arrival_rates  = TRAINING_SCENARIOS[scenario_name]
        episode_seed   = BASE_SEED + episode

        total_reward, _ = run_episode(
            controller    = controller,
            arrival_rates = arrival_rates,
            seed          = episode_seed,
            steps         = STEPS_PER_EPISODE,
            update_table  = True,
        )
        reward_history.append(total_reward)

        if episode % LOG_INTERVAL == 0 or episode == N_EPISODES - 1:
            window     = reward_history[-LOG_INTERVAL:]
            avg_reward = sum(window) / len(window)
            print(
                f"  Ep {episode:>4d}/{N_EPISODES}  |  "
                f"scenario: {scenario_name:<12}  |  "
                f"reward: {total_reward:>8.1f}  |  "
                f"avg({len(window)}ep): {avg_reward:>8.1f}  |  "
                f"ε: {controller.epsilon:.4f}"
            )

    print("=" * 64)
    print("  Training complete.")
    print("=" * 64)

    return controller


def evaluate(
    controller:    QLearningTrafficController,
    label:         str,
    arrival_rates: Dict[str, float],
    seed:          int = 999,
) -> None:
    """تقييم المتحكم بسياسة جشعة (بدون استكشاف) وطباعة الملخص."""
    was_training  = controller.training
    saved_epsilon = controller.epsilon
    controller.training = False
    controller.epsilon  = 0.0

    _, metrics = run_episode(
        controller    = controller,
        arrival_rates = arrival_rates,
        seed          = seed,
        steps         = STEPS_PER_EPISODE,
        update_table  = False,
    )

    print(f"\n{'─' * 64}")
    print(f"  EVALUATION: {label}")
    print(f"  Arrival rates: {arrival_rates}")
    print(metrics.summary())

    # استعادة الإعدادات الأصلية
    controller.training = was_training
    controller.epsilon  = saved_epsilon


def evaluate_to_dict(
    controller:    QLearningTrafficController,
    arrival_rates: Dict[str, float],
    seed:          int = 999,
) -> Dict[str, float]:
    """
    تقييم المتحكم وإرجاع المقاييس كـ dict دون تعديل دائم على المتحكم.

    المفاتيح: total_passed, cars_left, avg_wait, max_wait, avg_queue, throughput
    """
    was_training  = controller.training
    saved_epsilon = controller.epsilon
    controller.training = False
    controller.epsilon  = 0.0

    _, metrics = run_episode(
        controller    = controller,
        arrival_rates = arrival_rates,
        seed          = seed,
        steps         = STEPS_PER_EPISODE,
        update_table  = False,
    )

    controller.training = was_training
    controller.epsilon  = saved_epsilon

    return {
        "total_passed": float(metrics.total_passed),
        "cars_left":    float(metrics.cars_left_in_queue),
        "avg_wait":     metrics.average_wait_time() or 0.0,
        "max_wait":     float(metrics.max_wait_time() or 0),
        "avg_queue":    metrics.average_queue_length() or 0.0,
        "throughput":   metrics.throughput() or 0.0,
    }


def evaluate_all_scenarios(controller: QLearningTrafficController) -> None:
    """تقييم المتحكم على جميع EVAL_SCENARIOS بسياسة جشعة."""
    print("\n" + "=" * 64)
    print("  POST-TRAINING EVALUATION")
    print("  (greedy policy, no exploration, fixed seeds)")
    print("=" * 64)

    for name, rates in EVAL_SCENARIOS.items():
        evaluate(
            controller    = controller,
            label         = name.upper().replace("_", " "),
            arrival_rates = rates,
            seed          = 999,
        )

    print(f"\n{'─' * 64}")


def main() -> None:
    """الأنبوب الكامل: تقييم أساسي → تدريب → تقييم نهائي → حفظ Q-table."""
    # تقييم المتحكم غير المدرَّب كخط أساس
    print("=" * 64)
    print("  BASELINE EVALUATION (untrained controller)")
    print("=" * 64)
    baseline = QLearningTrafficController(
        min_green=MIN_GREEN, max_green=MAX_GREEN,
        yellow_duration=YELLOW_DURATION,
        alpha=ALPHA, gamma=GAMMA,
        epsilon=0.0, training=False,
    )
    for name, rates in EVAL_SCENARIOS.items():
        evaluate(baseline,
                 label=f"BASELINE — {name.upper().replace('_', ' ')}",
                 arrival_rates=rates)

    trained = train()
    evaluate_all_scenarios(trained)

    print("\n  Learned Q-table")
    print("  (* marks the preferred action in each state)")
    print()
    trained.print_q_table()
    save_q_table(trained, Q_TABLE_PATH)

    print("\n  To use this table in another script:")
    print("    from controllers.q_learning_controller import QLearningTrafficController")
    print("    from experiments.train_q_learning import load_q_table")
    print(f'    load_q_table(controller, "{Q_TABLE_PATH}")')
    print("    controller.training = False   # pure exploitation")


if __name__ == "__main__":
    main()
