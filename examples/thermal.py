"""Choose a controller on training scenarios and evaluate a new disturbance."""

from fuzzweave import Search
from fuzzweave.control import PID, Scenario, plant, simulate, tune


def main():
    training = {
        "nominal": (plant("thermal"), Scenario()),
        "slow": (plant("thermal", 0.85), Scenario(delay=2, noise=0.02, seed=8)),
    }
    controller, result = tune(training, Search(42, 18, 16))
    print("Objective calls", result.evaluations)
    test = Scenario(delay=4, noise=0.05, disturbance=-0.15, seed=999)
    for label, policy in [("fixed", PID(2, 1, 0)), ("tuned", controller)]:
        trace = simulate(plant("thermal", 1.10), policy, test)
        print(
            label,
            "loss",
            round(trace.loss, 5),
            "overshoot",
            round(trace.overshoot, 5),
            "integrated error",
            round(trace.iae, 5),
        )


if __name__ == "__main__":
    main()
