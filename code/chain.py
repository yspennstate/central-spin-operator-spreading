"""Central spin 0 coupled to n outer spins (Z0 Zb, strength J=1) and to the end of an XX chain of M spins.

    H = Z0 sum_b Zb + (g/2)(X0X1 + Y0Y1) + (kappa/2) sum_{k=1}^{M-1} (Xk Xk+1 + Yk Yk+1)

In the sector with outer field x the centre is free fermions: hopping g, kappa, kappa, ... and
potential 2x on site 0. The weight on an outer spin b != a of X_a(T) is
    w = E (1 - Re det((1 + V)/2)) / 2,   V = v(y_b=-1)^dag v(y_b=+1),   v = u(x_a)^dag u(x).
"""
import sys
from math import lgamma, log, ceil, sqrt, pi
import numpy as np


def one_particle(x, M, kappa, g, T):
    h = np.zeros((M + 1, M + 1))
    for k in range(M):
        h[k, k + 1] = h[k + 1, k] = g if k == 0 else kappa
    h[0, 0] = 2 * x
    e, q = np.linalg.eigh(h)
    return (q * np.exp(-1j * T * e)) @ q.T


def weight(n, M, kappa, g, T, points=41):
    m = n - 2                                   # spins other than a and b
    step = max(1, int(round(8 * sqrt(m) / (points - 1))))
    ks = [k for k in range(m % 1, m + 1) if abs(k - m // 2) % step == 0 and abs(2 * k - m) <= 4.2 * sqrt(m)]
    p = np.exp([lgamma(m + 1) - lgamma(k + 1) - lgamma(m - k + 1) - m * log(2) for k in ks])
    p /= p.sum()
    cache = {}

    def u(x):
        if x not in cache:
            cache[x] = one_particle(x, M, kappa, g, T)
        return cache[x]

    one = np.eye(M + 1)
    total = 0.0
    for k, pk in zip(ks, p):
        r = 2 * k - m
        for ya in (1, -1):
            v = {yb: u(r - ya + yb).conj().T @ u(r + ya + yb) for yb in (1, -1)}
            V = v[-1].conj().T @ v[1]
            total += pk / 2 * (1 - np.linalg.det((one + V) / 2).real) / 2
        cache.clear()
    return float(total)


if __name__ == "__main__":
    T = pi / 2
    for n in (64, 256, 1024, 4096):
        kappa = 2 * sqrt(n)
        M = int(ceil(2 * kappa))
        for c in (0.5, 1.0, 2.0):
            w = weight(n, M, kappa, sqrt(c * kappa), T)
            print("n=%5d M=%4d c=%.1f weight per spin %.4f" % (n, M, c, w), flush=True)
