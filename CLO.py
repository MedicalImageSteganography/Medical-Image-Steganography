import numpy as np
import time


def CLO(positions, fitness_func, Lb, Ub, max_iter):
    # Clouded Leopard Optimization (CLO)

    ub = Ub
    lb = Lb

    num_agents, num_variables = positions.shape
    cg_curve = np.zeros(max_iter)

    np.random.seed(None)  # Equivalent to rng('shuffle') in MATLAB

    fitness = np.zeros(num_agents)
    best_fitness = np.inf
    best_position = None

    start_time = time.time()

    # Main loop
    for iter in range(max_iter):
        # Fitness evaluation
        for i in range(num_agents):
            fitness[i] = fitness_func(positions[i, :])

            if fitness[i] < best_fitness:
                best_fitness = fitness[i]
                best_position = positions[i, :].copy()

        # Update positions
        A = 2 - iter * (2 / max_iter)  # Linearly decreases from 2 to 0

        for i in range(num_agents):
            for j in range(num_variables):
                r1 = np.random.rand()
                r2 = np.random.rand()

                A1 = 2 * A * r1 - A
                C1 = 2 * r2

                D_alpha = abs(C1 * best_position[j] - positions[i, j])
                positions[i, j] = best_position[j] - A1 * D_alpha

            # Boundary check
            positions[i, :] = np.maximum(
                np.minimum(positions[i, :], ub[i, :]),
                lb[i, :]
            )

        cg_curve[iter] = best_fitness

    elapsed_time = time.time() - start_time

    return best_fitness, cg_curve, best_position, elapsed_time
