"""||(v_+ - v_-)|0>||^2 on the lattice against its wide-band limit 4 G int_0^T |m|^2 sin^2(2t) dt.

J = 1, g^2 = c kappa, x = xi kappa, G = 2 c sqrt(1 - xi^2),
m(t) = d exp(G t / 2) int_t^T exp(-(G + i d) s) ds with d = 4.
"""
import numpy as np
from chain import one_particle

T, c = np.pi / 2, 1.0


def limit(xi):
    G, d = 2 * c * np.sqrt(1 - xi * xi), 4.0
    t = np.linspace(0, T, 4001)
    a = G + 1j * d
    m = d * np.exp(G * t / 2) * (np.exp(-a * t) - np.exp(-a * T)) / a
    f = np.abs(m) ** 2 * np.sin(2 * t) ** 2
    return 4 * G * float(np.sum((f[1:] + f[:-1]) / 2) * (t[1] - t[0]))


def lattice(xi, kappa):
    M = int(np.ceil(4 * kappa * T))
    x, g = xi * kappa, np.sqrt(c * kappa)
    u = lambda y: one_particle(y, M, kappa, g, T)
    e0 = np.zeros(M + 1)
    e0[0] = 1
    col = {yb: u(x - 1 + yb).conj().T @ (u(x + 1 + yb) @ e0) for yb in (1, -1)}
    return float(np.linalg.norm(col[1] - col[-1]) ** 2)


if __name__ == "__main__":
    for xi in (0.0, 0.3, 0.6, 0.9):
        print("xi=%.1f limit %.4f  lattice" % (xi, limit(xi)),
              " ".join("kappa=%d: %.4f" % (k, lattice(xi, k)) for k in (8, 16, 32, 64)), flush=True)
