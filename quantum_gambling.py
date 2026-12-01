import numpy as np
import pandas as pd
from pathlib import Path

def read_states(filename):
    df = pd.read_csv(filename, comment='#', header=None)

    states = {
        i: row.to_numpy(dtype=float)
        for i, row in df.iterrows()
    }

    return states

states = read_states(Path(__file__).resolve().parent / 'game1.csv')
N = len(states)

beliefs = {name: 1/N for name in states}

AXES = {
    'x': np.array([1, 0, 0]),
    'y': np.array([0, 1, 0]),
    'z': np.array([0, 0, 1])
}

DSIZE = 20

def measure(state, direction):
    if direction not in AXES:
        raise ValueError("Invalid measurement direction.")

    pup = 0.5 * (1 + np.dot(state, AXES[direction]))
    pup = np.round(pup * DSIZE) / DSIZE

    pdown = 1 - pup

    return {'+': pup, '-': pdown}

def update_beliefs(beliefs, direction, outcome):
    numerators = {}

    for name, prior in beliefs.items():
        likelihood = measure(states[name], direction)[outcome]
        numerators[name] = likelihood * prior

    denominator = sum(numerators.values())

    if denominator == 0:
        raise ValueError("Measurement outcome has zero probability.")

    updated = {}

    for name, numerator in numerators.items():
        updated[name] = numerator / denominator

    return updated



while True:
    direction = input("Measurement axis (x, y, z) or q: ")

    if direction == 'q':
        break

    outcome = input("Measurement outcome (+ or -): ")

    beliefs = update_beliefs(beliefs, direction, outcome)

    for name, probability in beliefs.items():
        print(f"State {name}: {probability:.4f}")

    print(f"Most likely state: {max(beliefs, key=beliefs.get)}")

