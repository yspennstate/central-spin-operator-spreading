"""Echo times Jt = pi q: compare Theta = 8 t F^2/(y(y^2-4)), y = x+1, with the coherent-state formulas,
and compute the weight exactly (integer arithmetic) at Jt = 2 pi for very large drives.  J = 1."""
import math
import random
from math import lgamma, log

import numpy as np

exec(open(__file__.replace("echo_formula_check.py", "generic_check.py")).read().split("rng = np.random")[0])


def direct(n, t, F, x, s=1):
    def alpha_phi(y):
        r = F / y
        return r * (np.exp(-1j * t * y) - 1), t * F**2 / y - r**2 * math.sin(t * y)

    def beta_theta(v):
        a1, f1 = alpha_phi(v - s)
        a2, f2 = alpha_phi(v + s)
        return (a2 - a1) * np.exp(1j * t * (v - s)), f2 - f1 - np.imag(a1 * np.conj(a2))

    b0, h0 = beta_theta(x)
    b1, h1 = beta_theta(x + 2)
    return h1 - h0 + np.imag(np.conj(b0) * b1)


worst = 0.0
for q in (1, 2, 3):
    for x in (10.0, 11.0, 24.0, 31.0):
        t, F, y = math.pi * q, 7.3, x + 1
        d = (direct(100, t, F, x) - 8 * t * F**2 / (y * (y * y - 4))) % (2 * math.pi)
        worst = max(worst, min(d, 2 * math.pi - d))
print("formula mismatch mod 2 pi:", worst)


def exact_weight(n, F2):
    """Jt = 2 pi: w_b = E (1 - cos Theta)/2 with Theta/2pi = 8 F^2/(y(y^2-4))."""
    N = n - 2
    tot = 0.0
    for k in range(N + 1):
        x = 2 * k - N - 1
        if abs(x) > 8 * math.isqrt(n):
            continue
        y = x + 1
        d = y * (y * y - 4)
        if d == 0:
            continue
        p = math.exp(lgamma(N + 1) - lgamma(k + 1) - lgamma(N - k + 1) - N * log(2))
        tot += p * (1 - math.cos(2 * math.pi * ((8 * F2 % d) / d))) / 2
    return tot


random.seed(2)
for n in (1000, 10000):
    for power in (1, 2, 3, 5):
        w = [exact_weight(n, (n**power + random.randrange(n**power))**2) for _ in range(40)]
        w += [exact_weight(n, (n**power)**2)]
        print(f"n={n:6d} F~n^{power}: min w {min(w):.3f}  mean {np.mean(w):.3f}")
