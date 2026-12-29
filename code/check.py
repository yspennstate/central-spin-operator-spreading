"""Checks of sectors.py against brute force, and of the two sizes (static and pulsed)."""
import numpy as np
from sectors import size_uniform, weights_general, random_hermitian, U

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], complex)
Z = np.diag([1.0, -1.0]).astype(complex)


def embed(op, k, m, D):
    """op on outer spin k of m, identity elsewhere; central space (dim D) comes first."""
    out = np.eye(D)
    for j in range(m):
        out = np.kron(out, op if j == k else I2)
    return out


def brute(K, M, c, d, a, t):
    n, D = len(c), K.shape[0]
    H = np.kron(K, np.eye(2 ** n)).astype(complex)
    for i in range(n):
        H += c[i] * np.kron(M, np.eye(2 ** n)) @ embed(Z, i, n, D) + d[i] * embed(Z, i, n, D)
    w, v = np.linalg.eigh(H)
    E = (v * np.exp(-1j * t * w)) @ v.conj().T
    O = E.conj().T @ embed(X, a, n, D) @ E
    total = D * 2 ** n
    out = {}
    for b in range(n):
        if b == a:
            continue
        T = O.reshape(D * 2 ** b, 2, 2 ** (n - b - 1), D * 2 ** b, 2, 2 ** (n - b - 1))
        half = (T[:, 0, :, :, 0, :] + T[:, 1, :, :, 1, :]) / 2
        out[b] = 1 - 2 * float(np.sum(np.abs(half) ** 2)) / total
    return out


rng = np.random.default_rng(7)
worst = 0.0
for D in (2, 3, 4):
    for _ in range(3):
        n = 5
        K, M = random_hermitian(D, 4.0, rng), random_hermitian(D, 1.0, rng)
        c, d = rng.uniform(0.5, 1.0, n), rng.uniform(-1, 1, n)
        t = float(rng.uniform(0.3, 2.0))
        x = brute(K, M, c, d, 1, t)
        y = weights_general(K, M, c, 1, t)
        worst = max(worst, max(abs(x[b] - y[b]) for b in x))
print("sector formula against brute force: largest difference", worst)
assert worst < 1e-10
for D in (2, 3):
    K, M = random_hermitian(D, 3.0, rng), random_hermitian(D, 1.0, rng)
    n = 9
    fast = size_uniform(K, M, n, 1.0, 0.8)
    slow = 1 + sum(weights_general(K, M, np.ones(n), 0, 0.8).values())
    assert abs(fast - slow) < 1e-10
print("fast binomial sum agrees with brute force")

# Static: how large can size / sqrt(n) be when K is searched over, D = 2, 4, 6
for D in (2, 4, 6):
    M = np.diag(np.linspace(-1, 1, D)).astype(complex)
    ns = (64, 256, 1024, 4096)
    best = [0.0] * len(ns)
    for _ in range(60):
        scale = 10 ** rng.uniform(-0.5, 2.0)
        K = random_hermitian(D, scale, rng)
        for i, n in enumerate(ns):
            best[i] = max(best[i], size_uniform(K, M, n, 1.0, 1.0))
    print("D =", D, "largest size found", [round(b, 2) for b in best],
          "over sqrt n", [round(b / n ** 0.5, 3) for b, n in zip(best, ns)])
