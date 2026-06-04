# run_compare_fixed_vs_smart.py
# Side-by-side comparison: FixedController vs RuleBasedSmartController.
# Run: python -m experiments.run_compare_fixed_vs_smart

from typing import Dict, Any, Optional, Tuple

from simulation.generator import CarGenerator
from simulation.intersection import Intersection
from simulation.metrics import Metrics
from simulation.simulator import Simulator
from controllers.fixed_controller import FixedController
from controllers.rule_based_controller import RuleBasedSmartController


# Each scenario holds shared traffic params and per-controller timing settings.
# Shared: name, description, arrival_rates, total_steps, seed.
# Fixed prefix: fixed_green_duration, fixed_yellow_duration.
# Smart prefix: smart_min_green, smart_max_green, smart_yellow_duration, smart_switch_threshold.

SCENARIOS: list[Dict[str, Any]] = [
    {
        "name": "Scenario 1 — Balanced Traffic",
        "description": (
            "All four directions receive an equal, moderate arrival rate. "
            "Demand is symmetric, so the fixed controller is not at a structural "
            "disadvantage — a useful sanity check for the smart controller."
        ),
        "arrival_rates":         {"N": 0.3, "S": 0.3, "E": 0.3, "W": 0.3},
        "total_steps":           200,
        "seed":                  42,
        # FixedController settings
        "fixed_green_duration":  10,
        "fixed_yellow_duration": 3,
        # RuleBasedSmartController settings
        "smart_min_green":       6,
        "smart_max_green":       18,
        "smart_yellow_duration": 3,
        "smart_switch_threshold": 3,
    },
    {
        "name": "Scenario 2 — Heavy East-West Traffic",
        "description": (
            "E/W lanes (main road) carry 2.5× more traffic than N/S lanes. "
            "The fixed controller is blind to this imbalance and wastes equal green "
            "time on the light N/S side — the smart controller should compensate."
        ),
        "arrival_rates":         {"N": 0.2, "S": 0.2, "E": 0.5, "W": 0.5},
        "total_steps":           200,
        "seed":                  42,
        "fixed_green_duration":  10,
        "fixed_yellow_duration": 3,
        "smart_min_green":       6,
        "smart_max_green":       18,
        "smart_yellow_duration": 3,
        "smart_switch_threshold": 3,
    },
    {
        "name": "Scenario 3 — Heavy North-South Traffic",
        "description": (
            "N/S lanes are the busy axis; E/W are light. "
            "Mirror of Scenario 2 — confirms neither controller is biased "
            "toward a particular axis."
        ),
        "arrival_rates":         {"N": 0.5, "S": 0.5, "E": 0.2, "W": 0.2},
        "total_steps":           200,
        "seed":                  42,
        "fixed_green_duration":  10,
        "fixed_yellow_duration": 3,
        "smart_min_green":       6,
        "smart_max_green":       18,
        "smart_yellow_duration": 3,
        "smart_switch_threshold": 3,
    },
]


def _run_simulation(intersection: Intersection,
                    generator: CarGenerator,
                    controller: Any,
                    total_steps: int) -> Metrics:
    """Wire up a Simulator and run it. Shared by run_fixed() and run_smart()."""
    metrics = Metrics()
    sim = Simulator(
        intersection=intersection,
        generator=generator,
        controller=controller,
        metrics=metrics,
    )
    sim.run(steps=total_steps, verbose=False)
    return metrics


def run_fixed(scenario: Dict[str, Any]) -> Metrics:
    """Run one scenario with FixedController and return its Metrics."""
    return _run_simulation(
        intersection=Intersection(),
        generator=CarGenerator(
            arrival_rates=scenario["arrival_rates"],
            seed=scenario["seed"],
        ),
        controller=FixedController(
            green_duration=scenario["fixed_green_duration"],
            yellow_duration=scenario["fixed_yellow_duration"],
        ),
        total_steps=scenario["total_steps"],
    )


def run_smart(scenario: Dict[str, Any]) -> Metrics:
    """Run one scenario with RuleBasedSmartController and return its Metrics."""
    return _run_simulation(
        intersection=Intersection(),
        generator=CarGenerator(
            arrival_rates=scenario["arrival_rates"],
            seed=scenario["seed"],          # same seed as fixed run — critical for fairness
        ),
        controller=RuleBasedSmartController(
            min_green=scenario["smart_min_green"],
            max_green=scenario["smart_max_green"],
            yellow_duration=scenario["smart_yellow_duration"],
            switch_threshold=scenario["smart_switch_threshold"],
        ),
        total_steps=scenario["total_steps"],
    )



def _pct_change(old: float, new: float) -> str:
    """
    Return a formatted percentage-change string: e.g. "-63.0%" or "+16.4%".
    Returns "N/A" if the base value is zero (avoids division by zero).
    """
    if old == 0:
        return "N/A"
    pct = (new - old) / abs(old) * 100
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}%"


def _compare_metric(
    label: str,
    fixed_val: Optional[float],
    smart_val: Optional[float],
    unit: str,
    lower_is_better: bool,
) -> Tuple[str, str]:
    """Build one comparison table row. Returns (formatted_line, winner)."""
    # Handle missing data gracefully
    if fixed_val is None or smart_val is None:
        return f"  {label:<26}: Fixed=N/A   Smart=N/A", "N/A"

    # Determine the winner
    if lower_is_better:
        if smart_val < fixed_val:
            winner = "Smart"
        elif fixed_val < smart_val:
            winner = "Fixed"
        else:
            winner = "Tie"
    else:
        if smart_val > fixed_val:
            winner = "Smart"
        elif fixed_val > smart_val:
            winner = "Fixed"
        else:
            winner = "Tie"

    diff = smart_val - fixed_val
    sign = "+" if diff >= 0 else ""
    pct  = _pct_change(fixed_val, smart_val)

    winner_tag = f"  << {winner} wins" if winner != "Tie" else "  (Tie)"

    line = (
        f"  {label:<26}: "
        f"Fixed={fixed_val:7.2f} {unit}   "
        f"Smart={smart_val:7.2f} {unit}   "
        f"diff={sign}{diff:.2f} ({pct}){winner_tag}"
    )
    return line, winner


def print_comparison(scenario: Dict[str, Any],
                     fixed_m: Metrics,
                     smart_m: Metrics) -> None:
    """Print scenario header, both metrics summaries, and side-by-side comparison."""
    W = 70  # line width for section dividers

    # Scenario header
    print()
    print("=" * W)
    print(f"  {scenario['name']}")
    print("=" * W)
    print(f"  {scenario['description']}")
    print()
    print(f"  Shared settings")
    print(f"    Steps         : {scenario['total_steps']}")
    print(f"    Seed          : {scenario['seed']}")
    print(f"    Arrival rates : {scenario['arrival_rates']}")
    print()
    print(f"  FixedController settings")
    print(f"    Green / Yellow: "
          f"{scenario['fixed_green_duration']} / {scenario['fixed_yellow_duration']} steps")
    print()
    print(f"  RuleBasedSmartController settings")
    print(f"    Min / Max green   : "
          f"{scenario['smart_min_green']} / {scenario['smart_max_green']} steps")
    print(f"    Yellow duration   : {scenario['smart_yellow_duration']} steps")
    print(f"    Switch threshold  : {scenario['smart_switch_threshold']} cars")

    # Individual summaries
    print()
    print("-" * W)
    print("  [Fixed Controller]")
    print("-" * W)
    print(fixed_m.summary())

    print()
    print("-" * W)
    print("  [Rule-Based Smart Controller]")
    print("-" * W)
    print(smart_m.summary())

    # Comparison table
    print()
    print("-" * W)
    print("  COMPARISON  (positive diff = Smart is higher, negative = Smart is lower)")
    print("-" * W)

    winners = []

    # Metrics where lower is better
    for label, f_val, s_val, unit in [
        ("Avg wait time",     fixed_m.average_wait_time(),   smart_m.average_wait_time(),   "steps"),
        ("Max wait time",     fixed_m.max_wait_time(),       smart_m.max_wait_time(),       "steps"),
        ("Avg queue length",  fixed_m.average_queue_length(), smart_m.average_queue_length(), "cars"),
        ("Cars left in queue",
            float(fixed_m.cars_left_in_queue), float(smart_m.cars_left_in_queue), "cars"),
    ]:
        line, winner = _compare_metric(label, f_val, s_val, unit, lower_is_better=True)
        print(line)
        winners.append(winner)

    # Throughput — higher is better
    line, winner = _compare_metric(
        "Throughput rate",
        fixed_m.throughput(), smart_m.throughput(),
        "cars/step", lower_is_better=False,
    )
    print(line)
    winners.append(winner)

    # Verdict
    smart_wins = winners.count("Smart")
    fixed_wins = winners.count("Fixed")

    print()
    if smart_wins > fixed_wins:
        verdict = f"Smart controller wins  ({smart_wins}/{len(winners)} metrics)"
    elif fixed_wins > smart_wins:
        verdict = f"Fixed controller wins  ({fixed_wins}/{len(winners)} metrics)"
    else:
        verdict = "Tie — both controllers performed equally"

    print(f"  Verdict: {verdict}")
    print("=" * W)


def main() -> None:
    """Run all scenarios, compare Fixed vs Smart, and print results."""
    print("Fixed vs Rule-Based Smart Controller — Comparison Runner")
    print(f"Running {len(SCENARIOS)} scenario(s), 2 controllers each ...\n")

    for scenario in SCENARIOS:
        fixed_metrics = run_fixed(scenario)
        smart_metrics = run_smart(scenario)
        print_comparison(scenario, fixed_metrics, smart_metrics)

    print("\nAll comparisons complete.")


if __name__ == "__main__":
    main()
