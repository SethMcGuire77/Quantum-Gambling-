import numpy as np

# Constants
SIGMA_x = np.array([[0, 1], [1, 0]])
SIGMA_y = np.array([[0, -1j], [1j, 0]])
SIGMA_z = np.array([[1, 0], [0, -1]])

states = {
    '+z' : np.array([1, 0], dtype=complex),
    '-z' : np.array([0, 1], dtype=complex),
    '+x' : np.array([1/np.sqrt(2), 1/np.sqrt(2)], dtype=complex),
    '-x' : np.array([1/np.sqrt(2), -1/np.sqrt(2)], dtype=complex),
    '+y' : np.array([1/np.sqrt(2), 1j/np.sqrt(2)], dtype=complex),
    '-y' : np.array([1/np.sqrt(2), -1j/np.sqrt(2)], dtype=complex)
}

beliefs = {name: 1/len(states) for name in states}


def inner_product(state1, state2):
    state1 = np.asarray(state1, dtype=complex)
    state2 = np.asarray(state2, dtype=complex)
    if state1.shape == state2.shape:
        return np.vdot(state1, state2)
    else:
        raise ValueError("States are of different dimension.")

def measure(state, direction):
    if direction == 'x':
        pup = np.abs(inner_product(states['+x'], state))**2
        pdown = np.abs(inner_product(states['-x'], state))**2
    elif direction == 'y':
        pup = np.abs(inner_product(states['+y'], state))**2
        pdown = np.abs(inner_product(states['-y'], state))**2
    elif direction == 'z':
        pup = np.abs(inner_product(states['+z'], state))**2
        pdown = np.abs(inner_product(states['-z'], state))**2
    final = {'+': pup, '-' : pdown}
    return final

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

beliefs = {name: 1/len(states) for name in states}

