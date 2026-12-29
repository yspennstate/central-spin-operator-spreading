"""Three figures for the chain: weight against n, against time, and the lattice against its limit."""
from math import lgamma, log, ceil, sqrt, pi
import numpy as np
from chain_limit import limit, lattice
from tikzplot import Plot


def spectrum(x, M, kappa, g):
    h = np.zeros((M + 1, M + 1))
    i = np.arange(M)
    h[i, i + 1] = h[i + 1, i] = kappa
    h[0, 1] = h[1, 0] = g
    h[0, 0] = 2 * x
    return np.linalg.eigh(h)


def weights(n, times, c=1.0, lam=2.0, points=33):
    """Weight per outer spin at each time; chain length ceil(4 kappa max(times)) (J = 1)."""
    kappa = lam * sqrt(n)
    M, g = int(ceil(4 * kappa * max(times))), sqrt(c * kappa)
    m = n - 2
    step = max(1, int(round(8 * sqrt(m) / (points - 1))))
    ks = [k for k in range(m + 1) if (k - m // 2) % step == 0 and abs(2 * k - m) <= 4.2 * sqrt(m)]
    p = np.exp([lgamma(m + 1) - lgamma(k + 1) - lgamma(m - k + 1) - m * log(2) for k in ks])
    p /= p.sum()
    total = np.zeros(len(times))
    one = np.eye(M + 1)
    for k, pk in zip(ks, p):
        r = 2 * k - m
        cache = {}
        for x in (r - 2, r, r + 2):
            cache[x] = spectrum(x, M, kappa, g)
        for s, T in enumerate(times):
            u = {x: (q * np.exp(-1j * T * e)) @ q.T for x, (e, q) in cache.items()}
            for ya in (1, -1):
                v = {yb: u[r - ya + yb].conj().T @ u[r + ya + yb] for yb in (1, -1)}
                V = v[-1].conj().T @ v[1]
                total[s] += pk / 2 * (1 - np.linalg.det((one + V) / 2).real) / 2
    return total


out = []
# against n
P = Plot((16, 1024), (0, 0.6), xlog=True, xlabel=r"$n$", ylabel=r"weight per outer spin at $Jt=\pi/2$",
         xticks=[16, 64, 256, 1024], yticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5])
for c, col in ((0.5, "green"), (1.0, "static"), (2.0, "grey")):
    ns = [16, 32, 64, 128, 256, 512, 1024]
    ws = [float(weights(n, [pi / 2], c=c)[0]) for n in ns]
    out.append("n-scan g^2=%.1f kappa: %s" % (c, " ".join("%d:%.4f" % t for t in zip(ns, ws))))
    print(out[-1], flush=True)
    P.line(ns, ws, col, "thick", label=r"$g^2=%g\,J\kappa$" % c)
    P.dots(ns, ws, col, 1.6)
open("figs/chain_n.tex", "w", newline="\n").write(P.render(legend_at="se"))

# against time
times = [pi * i / 16 for i in range(1, 17)]
P = Plot((0, pi), (0, 0.6), xlabel=r"time $Jt$", ylabel=r"weight per outer spin",
         xticks=[0, pi / 4, pi / 2, 3 * pi / 4, pi], yticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5])
for n, col in ((64, "green"), (256, "static")):
    ws = [float(w) for w in weights(n, times)]
    out.append("t-scan n=%d: %s" % (n, " ".join("%.4f" % w for w in ws)))
    print(out[-1], flush=True)
    P.line([0] + times, [0] + ws, col, "thick", label="$n=%d$" % n)
open("figs/chain_time.tex", "w", newline="\n").write(P.render(legend_at="se"))

# lattice against limit
P = Plot((0, 0.9), (0, 3.2), xlabel=r"$\xi=x/\kappa$", ylabel=r"$\|(v_+-v_-)|0\rangle\|^2$",
         xticks=[0, 0.3, 0.6, 0.9], yticks=[0, 1, 2, 3])
xs = [0.05 * i for i in range(19)]
for k, col in ((8, "grey"), (32, "green")):
    P.line(xs, [lattice(x, k) for x in xs], col, "thick", label=r"lattice, $\kappa=%d\,J$" % k)
P.line(xs, [limit(x) for x in xs], "pulse", "dashed", label=r"$q(\xi)$")
open("figs/chain_lim.tex", "w", newline="\n").write(P.render(legend_at="se"))
open("chain_numbers.txt", "w", newline="\n").write("\n".join(out) + "\n")
