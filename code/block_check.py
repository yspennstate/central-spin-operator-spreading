"""Blocks of m fermion sites with all hoppings kappa/m give the same det((1+V)/2) as one chain."""
import numpy as np


def one_particle(h, x, T):
    a = h.copy()
    a[0, 0] = 2 * x
    e, q = np.linalg.eigh(a)
    return (q * np.exp(-1j * T * e)) @ q.T


def det_value(h, r, ya, T):
    u = lambda x: one_particle(h, x, T)
    v = {yb: u(r - ya + yb).conj().T @ u(r + ya + yb) for yb in (1, -1)}
    return complex(np.linalg.det((np.eye(len(h)) + v[-1].conj().T @ v[1]) / 2))


M, m, kappa, g, T = 5, 4, 3.0, 1.6, 1.3
chain = np.zeros((M + 1, M + 1))
for k in range(M):
    chain[k, k + 1] = chain[k + 1, k] = g if k == 0 else kappa
blocks = np.zeros((1 + M * m, 1 + M * m))
blocks[0, 1:m + 1] = blocks[1:m + 1, 0] = g / np.sqrt(m)
for k in range(M - 1):
    a, b = slice(1 + k * m, 1 + (k + 1) * m), slice(1 + (k + 1) * m, 1 + (k + 2) * m)
    blocks[a, b] = blocks[b, a] = kappa / m
worst = max(abs(det_value(chain, r, ya, T) - det_value(blocks, r, ya, T)) for r in (-3, 1, 2) for ya in (1, -1))
print("largest difference %.1e" % worst)
print("sum of |one-particle energies|: chain %.6f blocks %.6f" % (np.abs(np.linalg.eigvalsh(chain)).sum(),
                                                                 np.abs(np.linalg.eigvalsh(blocks)).sum()))
