"""Single fundamental-mode NCME with the residual minimizer of equation (29)."""
import numpy as np
from scipy.linalg import solveh_banded


def curvature(n, penalty):
    # Lower bands of 2 D.T D / penalty; D has Neumann end rows [-1, 1].
    bands = np.zeros((3, n))
    bands[0] = 6
    bands[0, [0, -1]] = 2
    bands[1, :-1] = -4
    bands[1, [0, -2]] = -3
    bands[2, :-2] = 1
    return bands * (2 / penalty)


def solve(bands, diagonal, rhs):
    matrix = bands.copy()
    matrix[0] += diagonal
    return solveh_banded(matrix, rhs, lower=True, check_finite=False)


def extract(wave, fs=6400, f0=50, alpha=1e-5, mu=1e-5, tau=0.001,
            gamma=0.25, max_iter=80, tolerance=1e-8):
    x = np.asarray(wave, dtype=np.float64)
    penalty = curvature(len(x), alpha)
    smooth = curvature(len(x), mu)
    f = np.full(len(x), float(f0))
    v, residual, dual = np.zeros((3, len(x)))
    old = np.zeros_like(x)
    # Condition-independent noise radius from the MAD of first differences.
    epsilon = np.median(np.abs(np.diff(x) - np.median(np.diff(x)))) * np.sqrt(len(x)/2) / 0.67449
    for step in range(1, max_iter + 1):
        phase = (2*np.pi/fs) * (np.cumsum(f) - f[0])
        c, s = np.cos(phase), np.sin(phase)
        error = x - old - residual - dual
        noise = error * min(1., epsilon / max(np.linalg.norm(error), 1e-15)) if step > 1 else np.zeros_like(x)
        target = x - noise - dual
        u = solve(penalty, c*c, c*(target - residual - v*s))
        v = solve(penalty, s*s, s*(target - residual - u*c))
        mode = u*c + v*s
        increment = fs*(v*np.gradient(u) - u*np.gradient(v)) / (2*np.pi*np.maximum(u*u+v*v, 1e-12))
        delta = solve(smooth, 1., increment)
        # Equation (29), with the IF mismatch estimated by demodulation.
        weight = alpha * np.minimum(np.abs(increment), fs/2)**4
        residual = weight / (weight + 2*tau*tau) * (target - mode)
        dual += mode + residual + noise - x
        change = np.sum((mode-old)**2) / max(np.sum(mode**2), 1e-15)
        if step > 1 and change <= tolerance:
            break
        old = mode
        f = np.clip(f + gamma*delta, 1., fs/2-1)
    return mode.astype(np.float32), step
