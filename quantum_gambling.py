import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# Configuration and Constants
# ============================================================

AXES = {
    'x': np.array([1, 0, 0]),
    'y': np.array([0, 1, 0]),
    'z': np.array([0, 0, 1])
}

OUTCOMES = ('+', '-')

DSIZE = 20
MEASUREMENT_COST = 1
INCORRECT_GUESS_COST = 5


# ============================================================
# State Initialization
# ============================================================

def read_states(filename):
    df = pd.read_csv(filename, comment='#', header=None)

    return {
        i: row.to_numpy(dtype=float)
        for i, row in df.iterrows()
    }


states = read_states(Path(__file__).resolve().parent / 'game1.csv')
N = len(states)


def initialize_beliefs():
    return {name: 1 / N for name in states}


# ============================================================
# Quantum Mechanics
# ============================================================

def measure(state, direction):
    """Calculate measurement probabilities using the Born rule."""

    if direction not in AXES:
        raise ValueError("Invalid measurement direction.")

    pup = 0.5 * (1 + np.dot(state, AXES[direction]))
    pup = np.round(pup * DSIZE) / DSIZE

    return {'+': pup, '-': 1 - pup}


# ============================================================
# Bayesian Inference
# ============================================================

def normalize(beliefs):
    """Normalize a probability distribution."""

    total = sum(beliefs.values())

    if total <= 0:
        raise ValueError("Probability distribution cannot be normalized.")

    return {
        name: probability / total
        for name, probability in beliefs.items()
    }


def outcome_probability(beliefs, direction, outcome):
    """Calculate the marginal probability of a measurement outcome."""

    return sum(
        prior * measure(states[name], direction)[outcome]
        for name, prior in beliefs.items()
    )


def update_beliefs(beliefs, direction, outcome):
    """Update the probability distribution using Bayes' theorem."""

    posterior = {
        name: prior * measure(states[name], direction)[outcome]
        for name, prior in beliefs.items()
    }

    return normalize(posterior)


def eliminate_state(beliefs, state):
    """Eliminate an incorrectly guessed state."""

    updated = beliefs.copy()
    updated[state] = 0.0

    return normalize(updated)


def best_guess(beliefs):
    """Return the most probable state."""

    return max(beliefs, key=beliefs.get)


# ============================================================
# Information Theory
# ============================================================

def entropy(beliefs):
    """Calculate Shannon entropy in bits."""

    return -sum(
        p * np.log2(p)
        for p in beliefs.values()
        if p > 0
    )


def expected_entropy(beliefs, direction):
    """Calculate the expected entropy after a measurement."""

    expected_H = 0.0

    for outcome in OUTCOMES:
        probability = outcome_probability(beliefs, direction, outcome)

        if probability > 0:
            posterior = update_beliefs(beliefs, direction, outcome)
            expected_H += probability * entropy(posterior)

    return expected_H


def information_gain(beliefs, direction):
    """Calculate the expected reduction in entropy."""

    return entropy(beliefs) - expected_entropy(beliefs, direction)


def best_measurement(beliefs):
    """Select the measurement maximizing information gain."""

    return max(
        AXES,
        key=lambda direction: information_gain(beliefs, direction)
    )


# ============================================================
# Bayesian Decision Theory
# ============================================================

def total_guess_cost(beliefs):
    """Expected cost of guessing in descending probability order."""

    probabilities = sorted(beliefs.values(), reverse=True)

    return INCORRECT_GUESS_COST * sum(
        i * p for i, p in enumerate(probabilities)
    )


def measurement_cost(beliefs, direction):
    """Expected cost of measuring once and then guessing."""

    cost = MEASUREMENT_COST

    for outcome in OUTCOMES:
        probability = outcome_probability(beliefs, direction, outcome)

        if probability > 0:
            posterior = update_beliefs(beliefs, direction, outcome)
            cost += probability * total_guess_cost(posterior)

    return cost


def action_costs(beliefs):
    """Calculate the expected cost of every possible action."""

    costs = {'guess': total_guess_cost(beliefs)}

    costs.update({
        direction: measurement_cost(beliefs, direction)
        for direction in AXES
    })

    return costs


def best_action(beliefs):
    """Select the action minimizing expected cost."""

    costs = action_costs(beliefs)

    return min(costs, key=costs.get)


# ============================================================
# Display
# ============================================================

def display_status(beliefs, measurements, incorrect_guesses):

    score = (
        MEASUREMENT_COST * measurements
        + INCORRECT_GUESS_COST * incorrect_guesses
    )

    guess = best_guess(beliefs)

    gains = {
        direction: information_gain(beliefs, direction)
        for direction in AXES
    }

    costs = action_costs(beliefs)

    print("\n" + "=" * 50)

    print(f"Score:             {score}")
    print(f"Measurements:      {measurements}")
    print(f"Incorrect guesses: {incorrect_guesses}")

    print("\nCurrent beliefs:")

    for name, probability in sorted(
        beliefs.items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"State {name}: {probability:8.2%}")

    print(f"\nEntropy: {entropy(beliefs):.4f} bits")

    print("\nExpected information gain:")

    for direction, gain in gains.items():
        print(f"{direction}: {gain:.4f} bits")

    print("\nExpected costs:")

    for action, cost in costs.items():
        print(f"{action:>5}: {cost:.4f}")

    print("\nRecommendations:")
    print(f"Best measurement: {max(gains, key=gains.get)}")
    print(f"Best action:      {min(costs, key=costs.get)}")
    print(f"Best guess:       State {guess}")
    print(f"Confidence:       {beliefs[guess]:.2%}")

    print("=" * 50)


# ============================================================
# Interactive Game
# ============================================================

def main():

    beliefs = initialize_beliefs()

    measurements = 0
    incorrect_guesses = 0

    while True:

        display_status(beliefs, measurements, incorrect_guesses)

        action = input("\nAction (x, y, z, g, q): ").strip().lower()

        # Quit
        if action == 'q':
            break

        # Measurement
        elif action in AXES:

            outcome = input("Measurement outcome (+/-): ").strip()

            if outcome not in OUTCOMES:
                print("Invalid measurement outcome.")
                continue

            if outcome_probability(beliefs, action, outcome) <= 0:
                print("Impossible measurement outcome.")
                continue

            beliefs = update_beliefs(beliefs, action, outcome)
            measurements += 1

        # Guess
        elif action == 'g':

            guess = best_guess(beliefs)

            entry = input(
                f"Guess state [{guess}]: "
            ).strip()

            try:
                guessed_state = int(entry) if entry else guess
            except ValueError:
                print("Invalid state.")
                continue

            if guessed_state not in beliefs:
                print("Invalid state.")
                continue

            if beliefs[guessed_state] <= 0:
                print("This state has already been eliminated.")
                continue

            result = input("Correct guess? (y/n): ").strip().lower()

            if result == 'y':

                score = (
                    MEASUREMENT_COST * measurements
                    + INCORRECT_GUESS_COST * incorrect_guesses
                )

                print("\nCorrect guess!")
                print(f"Hidden state:      {guessed_state}")
                print(f"Measurements:      {measurements}")
                print(f"Incorrect guesses: {incorrect_guesses}")
                print(f"Final score:       {score}")

                break

            elif result == 'n':

                if all(
                    p == 0 for name, p in beliefs.items()
                    if name != guessed_state
                ):
                    print("Inconsistent result: no possible states remain.")
                    continue

                beliefs = eliminate_state(beliefs, guessed_state)
                incorrect_guesses += 1

            else:
                print("Invalid response.")

        else:
            print("Invalid action.")


if __name__ == '__main__':
    main()

