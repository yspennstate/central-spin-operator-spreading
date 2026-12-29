"""Operator size through a driven dispersive cavity, H = g(a+a^dag) + a^dag a * sum_b Z_b (J = 1), cavity vacuum.

In the sector x = sum of the z_b the cavity is a driven oscillator, so the echo W_x = U_{x+1}^dag U_{x-1} sends the
vacuum to an explicit coherent state exp(i theta)|beta>.  The weight of X_a(t) on spin b is
1/2 (1 - Re <W_{x0+1} 0 | W_{x0-1} 0>), x0 the field of the other n-2 spins, and it is averaged exactly over x0.
"""
import math

import numpy as np


def evolve(y, t, g, theta, beta):
    r = g / y
    theta = theta + np.imag(r * np.conj(beta))
    beta = (beta + r) * np.exp(-1j * y * t)
    theta = theta + np.imag(-r * np.conj(beta))
    beta = beta - r
    return theta + t * g * g / y, beta


def echo(x, t, g):
    th, be = evolve(x - 1.0, t, g, np.zeros_like(x), np.zeros_like(x, dtype=complex))
    return evolve(x + 1.0, -t, g, th, be)


def size(n, g, t):
    """n odd; returns the sum of the weights over the n-1 other spins."""
    m = n - 2
    sd = math.sqrt(m)
    lo = max(0, int(m / 2 - 6 * sd))
    hi = min(m, int(m / 2 + 6 * sd) + 1)
    k = np.arange(lo, hi + 1)
    x0 = (2 * k - m).astype(float)
    logp = np.array([math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1) for i in k]) - m * math.log(2)
    p = np.exp(logp)
    th1, b1 = echo(x0 + 1, t, g)
    th2, b2 = echo(x0 - 1, t, g)
    ov = np.exp(1j * (th2 - th1) - 0.5 * np.abs(b1) ** 2 - 0.5 * np.abs(b2) ** 2 + np.conj(b1) * b2)
    w = 0.5 * (1 - ov.real)
    return (n - 1) * float(np.sum(p * w) / np.sum(p))


if __name__ == "__main__":
    t = 0.7
    ns = [10 ** 3 + 1, 10 ** 4 + 1, 10 ** 5 + 1, 10 ** 6 + 1, 10 ** 7 + 1]
    for label, gam in (("g = 1", 0.0), ("g = n^0.25", 0.25), ("g = n^0.5", 0.5), ("g = n^0.75", 0.75)):
        vals = [size(n, n ** gam if gam else 1.0, t) for n in ns]
        slopes = [math.log(b / a) / math.log(10) for a, b in zip(vals, vals[1:])]
        print(label, "sizes", ["%.4g" % v for v in vals], "exponents", ["%.3f" % s for s in slopes],
              "predicted %.3f" % min(1.0, 0.5 + 2 * gam / 3))
    n = 10 ** 6 + 1
    gs = [2.0 ** k for k in range(2, 15)]
    print("n=1e6: N/(sqrt n g^(2/3)):", ["%.3f" % (size(n, g, t) / (math.sqrt(n) * g ** (2 / 3))) for g in gs])
