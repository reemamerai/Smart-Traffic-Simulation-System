# run_fixed_simulation.py
# Runs the FixedController on several traffic scenarios and prints metrics.
# Run: python -m experiments.run_fixed_simulation

from typing import Dict, Any

from simulation.generator import CarGenerator
from simulation.intersection import Intersection
from simulation.metrics import Metrics
from simulation.simulator import Simulator
from controllers.fixed_controller import FixedController


# Each scenario dict defines traffic rates, timing, and seed for one run.

SCENARIOS: list[Dict[str, Any]] = [
    {
        "name": "Scenario 1 — Balanced Traffic",
        "description": (
            "All four directions receive an equal, moderate arrival rate. "
            "The fixed controller should perform reasonably well here because "
            "demand is symmetric and neither axis is starved."
        ),
        "arrival_rates":  {"N": 0.3, "S": 0.3, "E": 0.3, "W": 0.3},
        "total_steps":    200,
        "green_duration": 10,
        "yellow_duration": 3,
        "seed":           42,
        "verbose":        False,
    },
    {
        "name": "Scenario 2 — Heavy East-West Traffic",
        "description": (
            "E/W lanes (main road) carry twice the traffic of N/S lanes (side streets). "
            "The fixed controller splits green time equally, so E/W queues should grow "
            "noticeably — exactly the gap a smart controller would close."
        ),
        "arrival_rates":  {"N": 0.2, "S": 0.2, "E": 0.5, "W": 0.5},
        "total_steps":    200,
        "green_duration": 10,
        "yellow_duration": 3,
        "seed":           42,
        "verbose":        False,
    },
    {
        "name": "Scenario 3 — Heavy North-South Traffic",
        "description": (
            "N/S lanes are the busy axis; E/W are light. "
            "Mirror of Scenario 2, used to confirm the controller behaves "
            "symmetrically regardless of which axis is under pressure."
        ),
        "arrival_rates":  {"N": 0.5, "S": 0.5, "E": 0.2, "W": 0.2},
        "total_steps":    200,
        "green_duration": 10,
        "yellow_duration": 3,
        "seed":           42,
        "verbose":        False,
    },
]


def run_scenario(scenario: Dict[str, Any]) -> Metrics:
    """Build and run one scenario with FixedController. Returns the populated Metrics."""
    # Build each component from the scenario settings
    intersection = Intersection()
    generator    = CarGenerator(
                       arrival_rates=scenario["arrival_rates"],
                       seed=scenario["seed"],
                   )
    controller   = FixedController(
                       green_duration=scenario["green_duration"],
                       yellow_duration=scenario["yellow_duration"],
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
    print(f"  Steps          : {scenario['total_steps']}")
    print(f"  Seed           : {scenario['seed']}")
    print(f"  Arrival rates  : {scenario['arrival_rates']}")
    print(f"  Green / Yellow : {scenario['green_duration']} / {scenario['yellow_duration']} steps")
    print()



def main() -> None:
    """Run all scenarios in order and print a metrics summary for each."""
    print("Fixed-Cycle Controller — Experiment Runner")
    print(f"Running {len(SCENARIOS)} scenario(s) ...\n")

    for scenario in SCENARIOS:
        print_scenario_header(scenario)
        metrics = run_scenario(scenario)
        print(metrics.summary())

    print("\nAll scenarios complete.")


if __name__ == "__main__":
    main()
