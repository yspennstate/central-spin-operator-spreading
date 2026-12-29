"""Exact weight w_b at strong drives, averaged over many F: is the size near n/2?  J = 1."""
import numpy as np
from math import lgamma, log


def weight(n, t, F, s=1):
    N = n - 2
    k = np.arange(N + 1)
    k = k[np.abs(2 * k - N) <= 8 * np.sqrt(n)]
    p = np.exp([lgamma(N + 1) - lgamma(i + 1) - lgamma(N - i + 1) - N * log(2) for i in k])
    x = 2 * k - N - 1.0

    def alpha_phi(y):
        z = y == 0
        yy = np.where(z, 1.0, y)
        r = F / yy
        a = np.where(z, -1j * F * t, r * (np.exp(-1j * t * yy) - 1))
        f = np.where(z, 0.0, t * F**2 / yy - r**2 * np.sin(t * yy))
        return a, f

    def beta_theta(x):
        a1, f1 = alpha_phi(x - s)
        a2, f2 = alpha_phi(x + s)
        return (a2 - a1) * np.exp(1j * t * (x - s)), f2 - f1 - np.imag(a1 * np.conj(a2))

    b0, h0 = beta_theta(x)
    b1, h1 = beta_theta(x + 2)
    Th = h1 - h0 + np.imag(np.conj(b0) * b1)
    return 0.5 * np.sum(p * (1 - np.exp(-np.abs(b1 - b0) ** 2 / 2) * np.cos(Th)))


rng = np.random.default_rng(1)
print("t      n      F1        mean w_b   sd      share with w_b<0.4")
for t in (2 * np.pi, np.pi, 0.7):
    for n in (1000, 10000, 100000):
        for F1 in (n**0.9, n**1.0, n**1.2):
            w = np.array([weight(n, t, F) for F in rng.uniform(F1, 2 * F1, 200)])
            print(f"{t:5.2f} {n:7d} {F1:10.3g}  {w.mean():.3f}   {w.std():.3f}   {np.mean(w < 0.4):.3f}")
