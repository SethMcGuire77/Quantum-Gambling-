import numpy as np
import pandas as pd
from pathlib import Path

# Configuration and Constants

AXES = {
    'x': np.array([1, 0, 0]),
    'y': np.array([0, 1, 0]),
    'z': np.array([0, 0, 1])
}

OUTCOMES = ('+', '-')

DSIZE = 20
MEASUREMENT_COST = 1
INCORRECT_GUESS_COST = 5
MAX_MEASUREMENTS = 20
LOOKAHEAD_DEPTH = 3


# State Initialization

def read_states(filename):
    df = pd.read_csv(
        filename,
        comment='#',
        header=None,
        sep=r'[,\s]+',
        engine='python'
    )

    vectors = df.to_numpy(dtype=float)

    if len(vectors) == 0:
        raise ValueError("No states provided.")

    if vectors.shape[1] != 3:
        raise ValueError("Each state must have three components.")

    if not np.all(np.isfinite(vectors)):
        raise ValueError("Invalid state components.")

    if np.any(np.linalg.norm(vectors, axis=1) > 1 + 1e-8):
        raise ValueError("Invalid Bloch vectors.")

    return dict(enumerate(vectors))


states = read_states(Path(__file__).resolve().parent / 'game1.csv')
N = len(states)


def initialize_beliefs():
    return {name: 1 / N for name in states}


# Quantum Mechanics

def measure(state, direction):
    """Calculate measurement probabilities using the Born rule."""

    if direction not in AXES:
        raise ValueError("Invalid measurement direction.")

    pup = 0.5 * (1 + np.dot(state, AXES[direction]))
    pup = np.round(pup * DSIZE) / DSIZE

    return {'+': pup, '-': 1 - pup}

PROBABILITIES = {
    name: {
        direction: measure(state, direction)
        for direction in AXES
    }
    for name, state in states.items()
}


# Bayesian Inference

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
        prior * PROBABILITIES[name][direction][outcome]
        for name, prior in beliefs.items()
    )


def update_beliefs(beliefs, direction, outcome):
    """Update the probability distribution using Bayes' theorem."""

    posterior = {
        name: prior * PROBABILITIES[name][direction][outcome]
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


# Information Theory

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


# Bayesian Decision Theory

def total_guess_cost(beliefs):
    """Expected cost of guessing in descending probability order."""

    probabilities = sorted(beliefs.values(), reverse=True)

    return INCORRECT_GUESS_COST * sum(
        i * p for i, p in enumerate(probabilities)
    )


def expected_future_cost(beliefs, depth):
    """Minimum expected cost within the lookahead horizon."""

    guess_cost = total_guess_cost(beliefs)

    if depth <= 0 or guess_cost <= MEASUREMENT_COST:
        return guess_cost

    return min(
        guess_cost,
        min(
            measurement_cost(beliefs, direction, depth)
            for direction in AXES
        )
    )


def measurement_cost(beliefs, direction, depth):
    """Expected cost of measuring and continuing optimally."""

    cost = MEASUREMENT_COST

    for outcome in OUTCOMES:

        probability = outcome_probability(
            beliefs, direction, outcome
        )

        if probability > 0:

            posterior = update_beliefs(
                beliefs, direction, outcome
            )

            cost += probability * expected_future_cost(
                posterior, depth - 1
            )

    return cost


def action_costs(beliefs, measurements=0):
    """Evaluate available actions."""

    remaining = MAX_MEASUREMENTS - measurements
    depth = min(LOOKAHEAD_DEPTH, remaining)

    costs = {'guess': total_guess_cost(beliefs)}

    if depth > 0:

        costs.update({
            direction: measurement_cost(
                beliefs, direction, depth
            )
            for direction in AXES
        })

    return costs


def best_action(beliefs, measurements=0):
    """Select the action minimizing expected future cost."""

    costs = action_costs(beliefs, measurements)

    return min(costs, key=costs.get)


# Display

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

    costs = action_costs(beliefs, measurements)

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


# Interactive Game

def main():

    beliefs = initialize_beliefs()

    measurements = 0
    incorrect_guesses = 0
    identified = False

    while measurements < MAX_MEASUREMENTS:

        display_status(
            beliefs,
            measurements,
            incorrect_guesses
        )

        action = best_action(beliefs, measurements)

        # Measurement
        if action in AXES:

            print(f"\nMeasure along {action.upper()}.")

            while True:

                outcome = input(
                    "Measurement outcome (+/-) or q: "
                ).strip().lower()

                if outcome == 'q':
                    return

                if outcome not in OUTCOMES:
                    print("Invalid outcome.")
                    continue

                if outcome_probability(
                    beliefs, action, outcome
                ) <= 0:
                    print("Impossible outcome.")
                    continue

                break

            beliefs = update_beliefs(
                beliefs, action, outcome
            )

            measurements += 1

        # Guess
        elif action == 'guess':

            guessed_state = best_guess(beliefs)

            print(f"\nGuess: State {guessed_state}")
            print(f"Confidence: {beliefs[guessed_state]:.2%}")

            while True:

                result = input(
                    "Correct guess? (y/n) or q: "
                ).strip().lower()

                if result == 'q':
                    return

                if result not in ('y', 'n'):
                    print("Invalid response.")
                    continue

                if result == 'n' and all(
                    p == 0
                    for name, p in beliefs.items()
                    if name != guessed_state
                ):
                    print("Inconsistent result.")
                    continue

                break

            if result == 'y':
                identified = True
                break

            beliefs = eliminate_state(
                beliefs, guessed_state
            )

            incorrect_guesses += 1

    score = (
        MEASUREMENT_COST * measurements
        + INCORRECT_GUESS_COST * incorrect_guesses
    )

    print("\n" + "=" * 50)
    print("GAME COMPLETE")
    print("=" * 50)

    if identified:
        print(f"Correct state:     {guessed_state}")
    else:
        print("Measurement limit reached.")

    print(f"Measurements:      {measurements}")
    print(f"Incorrect guesses: {incorrect_guesses}")
    print(f"Final score:       {score}")


if __name__ == '__main__':
    main()
