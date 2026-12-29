"""Smallest F^2 = k (integer, k >= kmin) at Jt = 2 pi for which the averaged weight over the sectors |y| >= 3,
W(k) = sum_y p_y (1 - cos(8 t k /(y(y^2-4))))/2, falls below a threshold.  Exact sector sums, tiny sizes only.
Usage: python -X utf8 least_stop_drive.py"""
import math
import numpy as np


def sectors(n):
    N = n - 2
    ys, ps = [], []
    for j in range(N + 1):
        y = 2 * j - N
        if abs(y) >= 3:
            ys.append(abs(y))
            ps.append(math.comb(N, j) / 2 ** N)
    ys = np.array(ys, dtype=np.float64)
    ps = np.array(ps)
    return 8.0 * 2 * math.pi / (ys * (ys * ys - 4)), ps


def least(n, thr, kmin, kmax, chunk=50000):
    g, p = sectors(n)
    best = None
    for s in range(kmin, kmax, chunk):
        k = np.arange(s, min(s + chunk, kmax), dtype=np.float64)[:, None]
        W = (p * 0.5 * (1 - np.cos(k * g))).sum(axis=1)
        i = int(np.argmin(W))
        j = np.nonzero(W <= thr)[0]
        if len(j):
            return int(k[j[0], 0]), float(W[j[0]])
        if best is None or W[i] < best[1]:
            best = (int(k[i, 0]), float(W[i]))
    return None, best


if __name__ == "__main__":
    for thr in (0.05, 0.03):
        print("threshold", thr)
        for n in (9, 13, 17, 21, 25, 29, 33, 37, 41):
            kmin = 4 * n * n
            r = least(n, thr, kmin, 6_000_000)
            if r[0] is None:
                print(n, "none up to 6e6, best", r[1])
            else:
                print(n, "F^2 =", r[0], "ln F^2 =", round(math.log(r[0]), 2), "W =", round(r[1], 4),
                      " ln F^2/sqrt(n) =", round(math.log(r[0]) / math.sqrt(n), 2))
