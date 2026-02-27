import numpy as np
import time


def MFO(X, objective_function, VRmin, VRmax, T):
    # Magnificent Frigatebird Optimization algorithm

    N, m = X.shape[0], X.shape[1]
    lb = VRmin[0, :]
    ub = VRmax[0, :]

    F = objective_function(X[:])
    best_idx = np.argmin(F)
    best_X = X[best_idx]
    Convergence_curve = np.zeros((T))
    best_value = float('inf')
    best_solution = np.zeros(m)
    t = 0
    ct = time.time()
    for t in range(1, T + 1):
        # Exploration phase
        X_new = np.copy(X)
        for i in range(N):
            CSi = [X[k] for k in range(N) if F[k] < F[i]]  # Eq. (4)
            if CSi:
                SSi = CSi[np.random.randint(len(CSi))]
                r = np.random.rand(m)
                I = np.random.choice([1, 2], size=m)
                X_new[i] = X[i] + (1 - 2 * r) * (SSi - I * X[i])  # Eq. (5)

        X_new = np.clip(X_new, lb, ub)
        F_new = objective_function(X[:])
        X[F_new < F] = X_new[F_new < F]  # Eq. (6)
        F[F_new < F] = F_new[F_new < F]

        # Exploitation phase
        # Phase 2: Diving Towards Dropped Prey (Exploitation)
        # Eq. (7), (8)
        r = np.random.rand(N, m)
        X_new += (1 - 2 * r) * (best_X - X) / t  # Eq. (7)

        X_new = np.clip(X_new, lb, ub)
        F_new = objective_function(X[:])
        X[F_new < F] = X_new[F_new < F]  # Eq. (8)
        F[F_new < F] = F_new[F_new < F]

        best_idx = np.argmin(F)
        best_X = X[best_idx]

        Convergence_curve[t-1] = best_X[0]
    best_value = Convergence_curve[T - 1]
    ct = time.time() - ct
    return best_value, Convergence_curve, best_X, ct