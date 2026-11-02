import numpy as np

# Constants
SIGMA_x = np.array([[0, 1], [1, 0]])
SIGMA_y = np.array([[0, -1j], [1j, 0]])
SIGMA_z = np.array([[1, 0], [0, -1]])


# True = spin up, False = spin down

choice = np.random.choice([True, False])
direction = np.random.choice(['x','y','z'])


# Build the States
def build_x_state(choice, direction):
    if direction == 'x':
        if choice == True:
            state = np.array([1, 0], dtype=complex)
        else:
            state = np.array([0, 1], dtype=complex)
    elif direction == 'y':
        if choice == True:
            state = np.array([0.5 + 0.5j, 0.5 - 0.5j], dtype=complex)
        else:
            state = np.array([0.5 - 0.5j, 0.5 + 0.5j], dtype=complex)
    elif direction == 'z':
        if choice == True:
            state = np.array([1/np.sqrt(2), 1/np.sqrt(2)], dtype=complex)
        else:
            state = np.array([1/np.sqrt(2), -1/np.sqrt(2)], dtype=complex)

    return state

def build_y_state(choice, direction):
    if direction == 'x':
        if choice == True:
            state = np.array([(1-1j)/2, (1+1j)/2], dtype=complex)
        else:
            state = np.array([(1+1j)/2, (1-1j)/2], dtype=complex)
    elif direction == 'y':
        if choice == True:
            state = np.array([1, 0], dtype=complex)
        else:
            state = np.array([0, 1], dtype=complex)
    elif direction == 'z':
        if choice == True:
            state = np.array([1/np.sqrt(2), 1/np.sqrt(2)], dtype=complex)
        else:
            state = np.array([1j/np.sqrt(2), -1j/np.sqrt(2)], dtype=complex)

    return state

def build_z_state(choice, direction):
    if direction == 'x':
        if choice == True:
            state = np.array([1/np.sqrt(2), 1/np.sqrt(2)], dtype=complex)
        else:
            state = np.array([1/np.sqrt(2), -1/np.sqrt(2)], dtype=complex)
    elif direction == 'y':
        if choice == True:
            state = np.array([1/np.sqrt(2), 1j/np.sqrt(2)], dtype=complex)
        else:
            state = np.array([1/np.sqrt(2), -1j/np.sqrt(2)], dtype=complex)
    elif direction == 'z':
        if choice == True:
            state = np.array([1, 0], dtype=complex)
        else:
            state = np.array([0, 1], dtype=complex)

    return state

# State Vector
def states(choice, direction):
    state_x = build_x_state(choice, direction)
    state_y = build_y_state(choice, direction)
    state_z = build_z_state(choice, direction)
    return np.array([state_x, state_y, state_z], dtype=complex)

# Measurement Probability
def measurement_probability(choice, direction, measure_direction):
    state_vectors = states(choice, direction)
    axes = {'x': 0, 'y': 1, 'z': 2}
    state = state_vectors[axes[measure_direction]]

    return np.abs(state)**2


# Perform a Measurement
def measure(choice, direction, measure_direction):
    probabilities = measurement_probability(choice, direction, measure_direction)
    outcome = np.random.choice([1, -1], p=probabilities)

    return outcome

