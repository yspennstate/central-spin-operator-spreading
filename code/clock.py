"""A constant Hamiltonian that does the work of the pulse.

Centre = clock (levels 0..D-1) times one spin. In the sector with outer field x,
    H(x) = Om N + V X_0 + x Z_0,   Om = 4J,   V_{jk} = (Om/8) max(0, 1 - |j-k|/K),
V being the Fejer pulse of degree K cut to the D clock levels (the pulse axis Y_0 of the
paper is turned to X_0, which makes H real). After T = pi/2J the clock has gone round once.
The ideal value of the weight per spin, averaged over the unknown clock position, is 3/8.
"""
import sys
import numpy as np
from math import lgamma, log


def evolution(x, D, K, J=1.0):
    Om, T = 4 * J, np.pi / (2 * J)
    j = np.arange(D)
    V = (Om / 8) * np.maximum(0.0, 1 - np.abs(j[:, None] - j[None, :]) / K)
    H = np.zeros((2 * D, 2 * D))
    H[:D, D:] = V
    H[D:, :D] = V
    H[:D, :D] = np.diag(Om * j + x)
    H[D:, D:] = np.diag(Om * j - x)
    w, Q = np.linalg.eigh(H)
    return (Q * np.exp(-1j * T * w)) @ Q.T


def weight(n, D, K, cut=4.0):
    """Mean weight on one outer spin b != a (all couplings 1), x' = field of the other n-2."""
    m = n - 2
    ks = [k for k in range(m + 1) if abs(2 * k - m) <= cut * m ** 0.5]
    logp = np.array([lgamma(m + 1) - lgamma(k + 1) - lgamma(m - k + 1) - m * log(2) for k in ks])
    p = np.exp(logp)
    cache = {}

    def U(x):
        if x not in cache:
            cache[x] = evolution(x, D, K)
        return cache[x]

    total = 0.0
    for k, pk in zip(ks, p):
        x = 2 * k - m
        Wp = U(x).conj().T @ U(x + 2)
        Wm = U(x - 2).conj().T @ U(x)
        total += pk * np.sum(np.abs(Wp - Wm) ** 2) / (2 * D) / 4
        cache.pop(x - 2, None)
    return float(total / p.sum()), float(p.sum())


if __name__ == "__main__":
    n, D, K = map(int, sys.argv[1:4])
    w, mass = weight(n, D, K)
    print("n=%d D=%d K=%d weight per spin %.4f (ideal 0.375), mass kept %.5f" % (n, D, K, w, mass), flush=True)
