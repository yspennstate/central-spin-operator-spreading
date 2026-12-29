"""Checks for the central-spin theorem.

V(g) = U(g+a) U(g-a)^dagger with U(g) = exp(it g.sigma). For |a|, |b| <= 1:
  (1)  ||V(g+b) - V(g-b)|| <= 12 t^2                      for every g
  (2)  ||V(g+b) - V(g-b)|| <= 8 (1 + 8t) / |g|            for |g| >= 4
and the size of the operator X_1(t) for small models, against 1 + 4t^2 + 8 K sqrt(n) (1+8t) min(12 t^2, 2).
"""
import itertools

import numpy as np

SIG = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def U(g, t):
    """exp(it g.sigma) for an array of field vectors g."""
    r = np.linalg.norm(g, axis=-1)
    s = t * np.sinc(t * r / np.pi)
    out = np.cos(t * r)[..., None, None] * np.eye(2) + 0j
    return out + 1j * s[..., None, None] * np.einsum("...k,kij->...ij", g, SIG)


def V(g, a, t):
    return U(g + a, t) @ U(g - a, t).conj().swapaxes(-1, -2)


def norm(m):
    return np.linalg.norm(m, ord=2, axis=(-2, -1))


def ball(rng, m, rmax):
    v = rng.normal(size=(m, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    return v * (rmax * rng.random(m) ** 0.25)[:, None]


def pointwise(samples=200000, seed=1):
    rng = np.random.default_rng(seed)
    worst1 = worst2 = 0.0
    for t in (0.03, 0.3, 1.0, 3.0, 10.0, 40.0):
        a, b = ball(rng, samples, 1.0), ball(rng, samples, 1.0)
        g = ball(rng, samples, 8.0)
        d = norm(V(g + b, a, t) - V(g - b, a, t))
        worst1 = max(worst1, float(np.max(d / (12 * t * t))))
        g = ball(rng, samples, 1.0) * np.exp(rng.uniform(np.log(4), np.log(400), samples))[:, None]
        size = np.linalg.norm(g, axis=1)
        keep = size >= 4
        d = norm(V(g + b, a, t) - V(g - b, a, t))
        worst2 = max(worst2, float(np.max((d * size / (8 * (1 + 8 * t)))[keep])))
    return worst1, worst2


def size_of_x1(c, f, t):
    """Exact operator size of X_1(t) for one central spin with fields f + sum z_a c_a."""
    n = len(c)
    z = np.array(list(itertools.product([1, -1], repeat=n - 1)))
    g = f + z @ c[1:]
    v = V(g, c[0], t).reshape((2,) * (n - 1) + (2, 2))
    total = 1.0
    for axis in range(n - 1):
        diff = np.take(v, 0, axis=axis) - np.take(v, 1, axis=axis)
        total += float(np.mean(np.sum(np.abs(diff) ** 2, axis=(-2, -1)) / 2)) / 4
    tr = np.einsum("...ii->...", v) / 2
    total += float(np.mean(1 - np.abs(tr) ** 2))  # weight on the central spin
    return total


if __name__ == "__main__":
    w1, w2 = pointwise()
    print("largest ratio to bound (1): %.3f   to bound (2): %.3f" % (w1, w2))
    rng = np.random.default_rng(3)
    kappa = 1.0
    K = np.sqrt(3 / kappa) * (np.sqrt(3) / kappa + 2)
    for n in (6, 10, 14):
        worst = 0.0
        for trial in range(20):
            c = rng.normal(size=(n, 3))
            c /= np.linalg.norm(c, axis=1)[:, None]
            f = rng.normal(size=3) * rng.uniform(0, 2)
            for t in (0.1, 0.5, 1.0, 3.0):
                bound = 1 + 4 * t * t + 8 * K * np.sqrt(n) * (1 + 8 * t) * min(12 * t * t, 2)
                worst = max(worst, size_of_x1(c, f, t) / bound)
        print("n=%d  largest size/bound %.4f" % (n, worst))
