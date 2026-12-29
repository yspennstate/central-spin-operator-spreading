"""Brute force on the whole spin system against the determinant formula of chain.py (tiny sizes)."""
import numpy as np
from itertools import product
from chain import one_particle

X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)


def op(N, sites):
    out = np.eye(1)
    for i in range(N):
        out = np.kron(out, sites.get(i, np.eye(2)))
    return out


n, M, kappa, g, T = 3, 3, 1.7, 1.3, 1.1
N = M + 1 + n                       # sites 0..M are the centre, then the outer spins
H = sum(op(N, {0: Z, M + 1 + b: Z}) for b in range(n))
for k in range(M):
    c = g if k == 0 else kappa
    H = H + c / 2 * (op(N, {k: X, k + 1: X}) + op(N, {k: Y, k + 1: Y}))
e, q = np.linalg.eigh(H)
U = (q * np.exp(-1j * T * e)) @ q.conj().T
A = U.conj().T @ op(N, {M + 1: X}) @ U


def weight_of(A, site):
    avg = sum(op(N, {site: P}) @ A @ op(N, {site: P}) for P in (np.eye(2), X, Y, Z)) / 4
    return float(np.linalg.norm(A - avg) ** 2 / 2 ** N)


brute = weight_of(A, M + 2)

total, count = 0.0, 0
for ya, r in product((1, -1), (1, -1)):
    u = lambda x: one_particle(x, M, kappa, g, T)
    v = {yb: u(r - ya + yb).conj().T @ u(r + ya + yb) for yb in (1, -1)}
    V = v[-1].conj().T @ v[1]
    total += (1 - np.linalg.det((np.eye(M + 1) + V) / 2).real) / 2
    count += 1
formula = float(total / count)
print("brute %.12f  determinant %.12f  difference %.1e" % (brute, formula, abs(brute - formula)))
