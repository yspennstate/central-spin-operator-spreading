"""Exact operator size for a central system in an Ising bath.

H = K + (sum_a c_a Z_a) M + sum_a d_a Z_a on a central space of dimension D.
Every Z_a commutes with H, so X_a(t) flips spin a and acts on the centre by
    W(x) = U(x - c_a)^+ U(x + c_a),   U(x) = exp(-i t (K + x M)),
    x = sum_{b != a} c_b z_b,
and the weight of spin b != a is the mean of |W(x' + c_b) - W(x' - c_b)|_2^2 / 4,
with x' the field of the other n - 2 spins and |.|_2 the normalised Hilbert-Schmidt norm.

For equal couplings x' takes n - 1 values, so the size costs O(n D^3), not 2^n D^3.
"""
import numpy as np
from math import lgamma, log


def U(K, M, x, t):
    """exp(-it(K + x M)) for a whole array of x at once."""
    H = K[None, :, :] + np.asarray(x, float)[:, None, None] * M[None, :, :]
    w, v = np.linalg.eigh(H)
    return (v * np.exp(-1j * t * w)[:, None, :]) @ np.conj(np.swapaxes(v, 1, 2))


def W(K, M, x, c, t):
    x = np.asarray(x, float)
    return np.conj(np.swapaxes(U(K, M, x - c, t), 1, 2)) @ U(K, M, x + c, t)


def binomial_law(m):
    """P(sum of m signs = 2k - m), k = 0..m."""
    logs = np.array([lgamma(m + 1) - lgamma(k + 1) - lgamma(m - k + 1) for k in range(m + 1)])
    return np.exp(logs - m * log(2.0))


def size_uniform(K, M, n, J, t):
    """1 + sum over b != a of the weight of spin b, all couplings equal to J."""
    D = K.shape[0]
    p = binomial_law(n - 2)
    x = J * (2 * np.arange(n - 1) - (n - 2))
    diff = W(K, M, x + J, J, t) - W(K, M, x - J, J, t)
    sq = np.sum(np.abs(diff) ** 2, axis=(1, 2)) / D
    return 1 + (n - 1) * float(np.dot(p, sq)) / 4


def weights_general(K, M, c, a, t):
    """Weights of all outer spins b != a for arbitrary couplings c (brute force, 2^(n-2))."""
    n, D = len(c), K.shape[0]
    out = {}
    for b in range(n):
        if b == a:
            continue
        rest = [i for i in range(n) if i not in (a, b)]
        signs = 1 - 2 * ((np.arange(2 ** len(rest))[:, None] >> np.arange(len(rest))) & 1)
        x = signs @ np.asarray(c, float)[rest]
        diff = W(K, M, x + c[b], c[a], t) - W(K, M, x - c[b], c[a], t)
        out[b] = float(np.mean(np.sum(np.abs(diff) ** 2, axis=(1, 2)) / D)) / 4
    return out


def random_hermitian(D, norm, rng):
    A = rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D))
    A = (A + A.conj().T) / 2
    return A * (norm / np.linalg.norm(A, 2))
