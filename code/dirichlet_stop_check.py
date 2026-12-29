"""Echo time Jt = 2 pi p.  All alpha_y vanish, so a flipped spin in the sector y = x0 (the sum of the other n-2 outer
spins) has weight (1 - cos Theta)/2, Theta = 8 t F^2/(y(y^2-4)), for |y| >= 3; the sectors |y| <= 2 get weight 1.
A drive F^2 = k from a Dirichlet search makes Theta a multiple of 2 pi (within a tolerance) on the sectors up to ymax."""
import math
import numpy as np
import sys
TM = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0


def parts(n, F2, ymax):
    t = 2 * math.pi * TM
    N = n - 2
    cov = mid = out = 0.0
    for j in range(N + 1):
        y = 2 * j - N
        p = math.comb(N, j) / 2 ** N
        if abs(y) < 3:
            mid += p
        else:
            th = 8 * t * F2 / (y * (y * y - 4))
            w = 0.5 * (1 - math.cos(th))
            if abs(y) <= ymax:
                cov += p * w
            else:
                out += p * w
    return cov, mid, out


def search(ys, L, tol, span=40_000_000):
    g = np.array([8.0 * TM / (y * (y * y - 4)) for y in ys])
    for start in range(L, L + span, 2_000_000):
        k = np.arange(start, start + 2_000_000, dtype=np.float64)[:, None]
        d = np.abs(k * g - np.round(k * g)).max(axis=1)
        i = np.nonzero(d <= tol)[0]
        if len(i):
            return int(k[i[0], 0]), float(d[i[0]])
    return None


import sys
tm = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
for n, ymax, tol in ([(42, 9, 0.05), (82, 13, 0.08)] if tm < 1 else [(41, 9, 0.05), (81, 13, 0.08), (121, 15, 0.10)]):
    ys = [y for y in range(3, ymax + 1) if y % 2 == (n - 2) % 2]
    L = 50 * n * n
    r = search(ys, L, tol)
    if r is None:
        print(n, ys, "none")
        continue
    k, d = r
    c, m, o = parts(n, k, ymax)
    cu = np.mean([parts(n, k + u, ymax)[0] for u in (0.37, 0.61, 0.83)])
    print(f"n={n} y in {ys} F^2={k} (F={math.sqrt(k):.0f}, n^0.75={n**0.75:.0f}) dist={d:.3f}: covered sectors {c:.4f} (untuned {cu:.4f}), |y|<=2 {m:.3f}, beyond {o:.3f}; size {1+(n-1)*(c+m+o):.2f}")
