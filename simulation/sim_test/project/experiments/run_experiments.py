# run_experiments.py — مشغّل تجارب Q-learning المتعددة
# يدرّب 4 إعدادات، يقيّمها، يرتّبها، ويحفظ أفضل Q-table.
# تشغيل: python -m experiments.run_experiments
#
# ── تصميم التجارب (متغير واحد في كل مرة) ──────────────────────────────────
#   A  balanced / decay=0.001  /  3k ep / clamp=ON  ← تشغيل قصير
#   B  balanced / decay=0.001  / 10k ep / clamp=ON  ← الإعداد الرئيسي
#   C  advanced / decay=0.001  / 10k ep / clamp=ON  ← مكافأة log-compressed
#   D  balanced / decay=0.0015 / 10k ep / clamp=ON  ← انحلال epsilon أسرع
#
#   A مقابل B → عدد الحلقات  |  B مقابل C → دالة المكافأة  |  B مقابل D → معدل epsilon
#
# ── قاعدة الترتيب ─────────────────────────────────────────────────────────
#   لكل سيناريو:  score = −avg_wait×1.0 − avg_queue×0.5 + throughput×10
#   المجموع الكلي: 2×heavy_NS + 2×heavy_EW + 1×balanced
#   السيناريوهات الكثيفة مُضاعفة الوزن لأنها الحالة الأصعب للتحكم التكيّفي

import math
import os
import random
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from controllers.q_learning_controller import QLearningTrafficController
from experiments.train_q_learning import (
    ALPHA, GAMMA,
    MIN_GREEN, MAX_GREEN, YELLOW_DURATION,
    BASE_SEED, STEPS_PER_EPISODE,
    EPSILON_START, EPSILON_END,
    TRAINING_SCENARIOS, EVAL_SCENARIOS,
    _reward_balanced, _reward_advanced,
    run_episode, evaluate_to_dict, save_q_table,
)

# مسار مجلد الحفظ — نفس مجلد هذا الملف
_HERE = os.path.dirname(os.path.abspath(__file__))


# ===========================================================================
# تعريف التجارب
# ===========================================================================

EXPERIMENTS: List[Dict[str, Any]] = [
    {
        "id":          "A",
        "label":       "balanced / decay=0.001 / 3k ep / clamp=ON",
        "reward_fn":   _reward_balanced,
        "reward_name": "balanced",
        "decay_rate":  0.001,
        "n_episodes":  3_000,
        "q_clamp":     True,
        "filename":    "q_table_run_A_balanced_3k.json",
    },
    {
        "id":          "B",
        "label":       "balanced / decay=0.001 / 10k ep / clamp=ON",
        "reward_fn":   _reward_balanced,
        "reward_name": "balanced",
        "decay_rate":  0.001,
        "n_episodes":  10_000,
        "q_clamp":     True,
        "filename":    "q_table_run_B_balanced_10k.json",
    },
    {
        "id":          "C",
        "label":       "advanced / decay=0.001 / 10k ep / clamp=ON",
        "reward_fn":   _reward_advanced,
        "reward_name": "advanced",
        "decay_rate":  0.001,
        "n_episodes":  10_000,
        "q_clamp":     True,
        "filename":    "q_table_run_C_advanced_10k.json",
    },
    {
        "id":          "D",
        "label":       "balanced / decay=0.0015 / 10k ep / clamp=ON",
        "reward_fn":   _reward_balanced,
        "reward_name": "balanced",
        "decay_rate":  0.0015,
        "n_episodes":  10_000,
        "q_clamp":     True,
        "filename":    "q_table_run_D_balanced_10k_fastdecay.json",
    },
]


# ===========================================================================
# التدريب
# ===========================================================================

def train_run(config: Dict[str, Any]) -> QLearningTrafficController:
    """تدريب متحكم جديد بإعدادات config؛ نفس بذرة التدريب لضمان المقارنة العادلة."""
    n_episodes = config["n_episodes"]
    decay_rate = config["decay_rate"]
    reward_fn  = config["reward_fn"]
    q_clamp    = config["q_clamp"]

    def epsilon_for(episode: int) -> float:
        """انحلال أسّي: EPSILON_START → EPSILON_END."""
        return EPSILON_END + (EPSILON_START - EPSILON_END) * math.exp(
            -decay_rate * episode
        )

    controller = QLearningTrafficController(
        min_green       = MIN_GREEN,
        max_green       = MAX_GREEN,
        yellow_duration = YELLOW_DURATION,
        alpha           = ALPHA,
        gamma           = GAMMA,
        epsilon         = EPSILON_START,
        training        = True,
        q_clamp         = q_clamp,
    )

    scenario_names = list(TRAINING_SCENARIOS.keys())
    rng = random.Random(BASE_SEED)   # بذرة ثابتة → نفس ترتيب السيناريوهات لكل التشغيلات
    reward_history: List[float] = []

    log_every = max(n_episodes // 10, 500)   # طباعة ~10 مرات لكل تشغيل

    for episode in range(n_episodes):
        controller.epsilon = epsilon_for(episode)
        scenario_name      = rng.choice(scenario_names)
        arrival_rates      = TRAINING_SCENARIOS[scenario_name]
        episode_seed       = BASE_SEED + episode

        total_reward, _ = run_episode(
            controller    = controller,
            arrival_rates = arrival_rates,
            seed          = episode_seed,
            steps         = STEPS_PER_EPISODE,
            update_table  = True,
            reward_fn     = reward_fn,
        )
        reward_history.append(total_reward)

        if episode % log_every == 0 or episode == n_episodes - 1:
            window     = reward_history[-log_every:]
            avg_reward = sum(window) / len(window)
            print(
                f"    ep {episode:>5d}/{n_episodes}  |  "
                f"ε={controller.epsilon:.4f}  |  "
                f"avg_reward({len(window)}ep) = {avg_reward:>7.3f}"
            )

    return controller


# ===========================================================================
# التقييم
# ===========================================================================

def evaluate_run(controller: QLearningTrafficController) -> Dict[str, Dict]:
    """تقييم المتحكم على كل EVAL_SCENARIOS وإرجاع {scenario_name: metrics_dict}."""
    return {
        name: evaluate_to_dict(controller=controller, arrival_rates=rates, seed=999)
        for name, rates in EVAL_SCENARIOS.items()
    }


# ===========================================================================
# الترتيب
# ===========================================================================

def scenario_score(m: Dict[str, float]) -> float:
    """
    درجة جودة سيناريو واحد (أعلى = أفضل).

    score = −avg_wait × 1.0  −  avg_queue × 0.5  +  throughput × 10

    avg_wait  → عقوبة أساسية (وقت الانتظار الأهم للمستخدم)
    avg_queue → عقوبة ثانوية (الازدحام التشغيلي)
    throughput → مكافأة كفاءة الإنتاجية
    """
    return (
        -m["avg_wait"]    * 1.0
        - m["avg_queue"]  * 0.5
        + m["throughput"] * 10.0
    )


def total_score(scenario_results: Dict[str, Dict]) -> float:
    """
    الدرجة الكلية المرجّحة عبر جميع السيناريوهات.

    total = 2×score(heavy_NS) + 2×score(heavy_EW) + 1×score(balanced)
    """
    return (
        2.0 * scenario_score(scenario_results["heavy_NS"])
        + 2.0 * scenario_score(scenario_results["heavy_EW"])
        + 1.0 * scenario_score(scenario_results["balanced"])
    )


# ===========================================================================
# طباعة النتائج
# ===========================================================================

_W = 76  # عرض الجدول


def _line(char: str = "─") -> str:
    return char * _W


def print_results_table(all_results: List[Dict]) -> None:
    """طباعة جدول المقاييس لكل تجربة وكل سيناريو."""
    print("\n" + "═" * _W)
    print("  EXPERIMENT RESULTS — PER-SCENARIO METRICS")
    print("═" * _W)
    print(
        f"  {'Run':<4}  {'Scenario':<12}  "
        f"{'Passed':>6}  {'Left':>5}  "
        f"{'AvgWait':>7}  {'MaxWait':>7}  "
        f"{'AvgQueue':>8}  {'Thrput':>7}  {'Score':>7}"
    )

    for entry in all_results:
        cfg = entry["config"]
        print(f"  {_line()}")
        print(f"  Run {cfg['id']}  {cfg['label']}")
        print(f"  {_line('·')}")
        for scenario_name, m in entry["scenario_results"].items():
            sc = scenario_score(m)
            print(
                f"  {'':4}  {scenario_name:<12}  "
                f"{int(m['total_passed']):>6}  {int(m['cars_left']):>5}  "
                f"{m['avg_wait']:>7.2f}  {int(m['max_wait']):>7}  "
                f"{m['avg_queue']:>8.2f}  {m['throughput']:>7.4f}  {sc:>+7.2f}"
            )
        ts = entry["total_score"]
        print(f"  {'':4}  {'─'*12}  {'':>6}  {'':>5}  {'':>7}  {'':>7}  {'':>8}  {'':>7}  {'─'*7}")
        print(f"  {'':4}  {'TOTAL SCORE':<12}  {'':>6}  {'':>5}  {'':>7}  {'':>7}  {'':>8}  {'':>7}  {ts:>+7.2f}")

    print("═" * _W)


def print_ranking(ranked: List[Dict]) -> None:
    """طباعة الترتيب النهائي مع تمييز الفائز."""
    print("\n" + "═" * _W)
    print("  RANKING  (higher score = better)")
    print(f"  Formula per scenario : −avg_wait×1.0 − avg_queue×0.5 + throughput×10")
    print(f"  Total                : 2×heavy_NS + 2×heavy_EW + 1×balanced")
    print("═" * _W)
    for rank, entry in enumerate(ranked, start=1):
        cfg   = entry["config"]
        score = entry["total_score"]
        tag   = "  ★ WINNER" if rank == 1 else ""
        print(f"  #{rank}  Run {cfg['id']}  {cfg['label']:<46}  {score:>+7.2f}{tag}")
    print("═" * _W)


def print_best_q_table(controller: QLearningTrafficController) -> None:
    """طباعة جدول Q للتشغيل الفائز."""
    print("\n  Learned Q-table for winning run")
    print("  (* marks the preferred action in each state)")
    print()
    controller.print_q_table()


# ===========================================================================
# الأنبوب الرئيسي
# ===========================================================================

def main() -> None:
    n = len(EXPERIMENTS)
    all_results: List[Dict] = []

    for i, config in enumerate(EXPERIMENTS, start=1):
        print(f"\n{'═' * _W}")
        print(f"  EXPERIMENT {config['id']}  ({i}/{n})  —  {config['label']}")
        print(f"{'═' * _W}")

        # تدريب
        print(f"  Training  ({config['n_episodes']:,} episodes) ...")
        controller = train_run(config)

        # حفظ Q-table الخاص بهذا التشغيل
        table_path = os.path.join(_HERE, config["filename"])
        save_q_table(controller, table_path)

        # تقييم
        print(f"  Evaluating on scenarios: {list(EVAL_SCENARIOS.keys())} ...")
        scenario_results = evaluate_run(controller)
        ts               = total_score(scenario_results)

        all_results.append({
            "config":           config,
            "controller":       controller,
            "scenario_results": scenario_results,
            "total_score":      ts,
        })
        print(f"  Total score for run {config['id']}: {ts:+.3f}")

    # ترتيب جميع التشغيلات تنازلياً
    ranked = sorted(all_results, key=lambda e: e["total_score"], reverse=True)

    # طباعة الجداول والترتيب
    print_results_table(all_results)
    print_ranking(ranked)

    # طباعة وحفظ أفضل Q-table
    best = ranked[0]
    print_best_q_table(best["controller"])

    best_path = os.path.join(_HERE, "q_table_best.json")
    save_q_table(best["controller"], best_path)

    # ملخص نهائي
    print(f"\n{'═' * _W}")
    print(f"  WINNER : Run {best['config']['id']}  —  {best['config']['label']}")
    print(f"  Score  : {best['total_score']:+.3f}")
    print(f"\n  Q-table files saved:")
    for entry in all_results:
        marker = "  ← best" if entry is best else ""
        print(f"    {entry['config']['filename']}{marker}")
    print(f"    q_table_best.json  ← copy of winning run")
    print(f"\n  Recommended: load q_table_best.json in your visual simulation.")
    print(f"{'═' * _W}")


if __name__ == "__main__":
    main()
