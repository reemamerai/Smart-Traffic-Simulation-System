# run_smart_simulation.py
# Runs RuleBasedSmartController on the same scenarios as run_fixed_simulation.py.
# Run: python -m experiments.run_smart_simulation

from typing import Dict, Any

from simulation.generator import CarGenerator
from simulation.intersection import Intersection
from simulation.metrics import Metrics
from simulation.simulator import Simulator
from controllers.rule_based_controller import RuleBasedSmartController


# Same three scenarios as run_fixed_simulation.py; timing params adapted for smart controller.

SCENARIOS: list[Dict[str, Any]] = [
    {
        "name": "Scenario 1 — Balanced Traffic",
        "description": (
            "All four directions receive an equal, moderate arrival rate. "
            "The smart controller should perform similarly to fixed here "
            "because demand is symmetric — a useful sanity check."
        ),
        "arrival_rates":    {"N": 0.3, "S": 0.3, "E": 0.3, "W": 0.3},
        "total_steps":      200,
        "min_green":        6,
        "max_green":        18,
        "yellow_duration":  3,
        "switch_threshold": 3,
        "seed":             42,
        "verbose":          False,
    },
    {
        "name": "Scenario 2 — Heavy East-West Traffic",
        "description": (
            "E/W lanes carry twice the traffic of N/S lanes. "
            "The smart controller should detect the growing E/W queue and "
            "extend green time on that axis, reducing average wait and queue length."
        ),
        "arrival_rates":    {"N": 0.2, "S": 0.2, "E": 0.5, "W": 0.5},
        "total_steps":      200,
        "min_green":        6,
        "max_green":        18,
        "yellow_duration":  3,
        "switch_threshold": 3,
        "seed":             42,
        "verbose":          False,
    },
    {
        "name": "Scenario 3 — Heavy North-South Traffic",
        "description": (
            "N/S lanes are the busy axis; E/W are light. "
            "Mirror of Scenario 2 — confirms the controller is not biased "
            "toward either axis."
        ),
        "arrival_rates":    {"N": 0.5, "S": 0.5, "E": 0.2, "W": 0.2},
        "total_steps":      200,
        "min_green":        6,
        "max_green":        18,
        "yellow_duration":  3,
        "switch_threshold": 3,
        "seed":             42,
        "verbose":          False,
    },
]


def run_scenario(scenario: Dict[str, Any]) -> Metrics:
    """Build and run one scenario with RuleBasedSmartController. Returns populated Metrics."""
    intersection = Intersection()
    generator    = CarGenerator(
                       arrival_rates=scenario["arrival_rates"],
                       seed=scenario["seed"],
                   )
    controller   = RuleBasedSmartController(
                       min_green=scenario["min_green"],
                       max_green=scenario["max_green"],
                       yellow_duration=scenario["yellow_duration"],
                       switch_threshold=scenario["switch_threshold"],
                   )
    metrics      = Metrics()

    sim = Simulator(
        intersection=intersection,
        generator=generator,
        controller=controller,
        metrics=metrics,
    )

    sim.run(steps=scenario["total_steps"], verbose=scenario["verbose"])
    return metrics


def print_scenario_header(scenario: Dict[str, Any]) -> None:
    """Print a readable banner before running a scenario."""
    width = 60
    print()
    print("=" * width)
    print(f"  {scenario['name']}")
    print("=" * width)
    print(f"  {scenario['description']}")
    print()
    print(f"  Steps             : {scenario['total_steps']}")
    print(f"  Seed              : {scenario['seed']}")
    print(f"  Arrival rates     : {scenario['arrival_rates']}")
    print(f"  Min / Max green   : {scenario['min_green']} / {scenario['max_green']} steps")
    print(f"  Yellow duration   : {scenario['yellow_duration']} steps")
    print(f"  Switch threshold  : {scenario['switch_threshold']} cars")
    print()



def main() -> None:
    """Run all scenarios and print a metrics summary for each."""
    print("Rule-Based Smart Controller — Experiment Runner")
    print(f"Running {len(SCENARIOS)} scenario(s) ...\n")

    for scenario in SCENARIOS:
        print_scenario_header(scenario)
        metrics = run_scenario(scenario)
        print(metrics.summary())

    print("\nAll scenarios complete.")


if __name__ == "__main__":
    main()
