"""Computes every plotted number of the paper and writes figs/*.tex and numbers.txt."""
import os
import sys
import numpy as np
from tikzplot import Plot
from sectors import U as U_static, binomial_law, random_hermitian, size_uniform

X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)
os.makedirs("figs", exist_ok=True)
NOTES = []


def save(name, plot, **kw):
    with open("figs/%s.tex" % name, "w", newline="\n") as f:
        f.write(plot.render(**kw))


def note(*a):
    NOTES.append(" ".join(str(v) for v in a))
    print(NOTES[-1], flush=True)


def dag(A):
    return np.conj(np.swapaxes(A, 1, 2))


def rot(axis, angle):
    w, v = np.linalg.eigh(axis)
    return (v * np.exp(-0.5j * angle * w)) @ v.conj().T


def U_pulse(x, t, alpha=np.pi / 2, h=None):
    """half evolution, rotation of the centre by alpha about Y, half evolution (J = 1)."""
    x = np.asarray(x, float)
    D = np.zeros((len(x), 2, 2), complex)
    D[:, 0, 0], D[:, 1, 1] = np.exp(-0.5j * t * x), np.exp(0.5j * t * x)
    if h is None:
        P = rot(Y, alpha)[None]
    else:
        H = x[:, None, None] * Z[None] + h * Y[None]
        w, v = np.linalg.eigh(H)
        P = (v * np.exp(-1j * (alpha / (2 * h)) * w)[:, None, :]) @ dag(v)
    return D @ P @ D


def changes(Ufun, xs):
    """|W(x'+1) - W(x'-1)|_2^2 / 4 for each x' in xs, W(x) = U(x-1)^+ U(x+1)."""
    xs = np.asarray(xs, float)
    Wp = dag(Ufun(xs)) @ Ufun(xs + 2)
    Wm = dag(Ufun(xs - 2)) @ Ufun(xs)
    d = Wp - Wm
    return np.sum(np.abs(d) ** 2, axis=(1, 2)) / d.shape[1] / 4


def size_of(Ufun, n):
    p = binomial_law(n - 2)
    xs = 2 * np.arange(n - 1) - (n - 2)
    return 1 + (n - 1) * float(p @ changes(Ufun, xs))


def static(K, M, t):
    return lambda x: U_static(K, M, x, t)


def pulsed(t, **kw):
    return lambda x: U_pulse(x, t, **kw)


def logspace(a, b, m):
    return np.unique(np.round(np.exp(np.linspace(np.log(a), np.log(b), m))).astype(int))


def even(ns):
    return np.unique(ns + ns % 2)


# ---------------------------------------------------------------- field distribution
n = 100
p = binomial_law(n)
xs = 2 * np.arange(n + 1) - n
P = Plot((-40, 40), (0, 0.085), xlabel=r"field $x=\sum_b c_bz_b$ (in units of $J$)", ylabel="probability",
         xticks=[-40, -30, -20, -10, 0, 10, 20, 30, 40], yticks=[0, 0.02, 0.04, 0.06, 0.08])
sel = np.abs(xs) <= 40
P.bars(xs[sel], p[sel], 1.3, "grey", label=r"$n=100$ outer spins")
P.vline(-2.5, "static")
P.vline(2.5, "static")
P.text(8, 0.07, "a window of width of order $J$")
save("field", P, legend_at="nw")

P = Plot((8, 4096), (0.01, 1.0), xlog=True, ylog=True, xlabel=r"number of outer spins $n$",
         ylabel=r"$\Pr(|x|\le 2J)$", xticks=[8, 16, 64, 256, 1024, 4096], yticks=[0.01, 0.03, 0.1, 0.3])
ns = even(logspace(8, 4096, 30))
pr = [float(binomial_law(m)[np.abs(2 * np.arange(m + 1) - m) <= 2].sum()) for m in ns]
P.dots(ns, pr, "black", label="exact")
P.line(ns, 3 * np.sqrt(2 / (np.pi * ns)), "static", "dashed", label=r"$3\sqrt{2/\pi n}$")
save("window", P, legend_at="ne")

# ---------------------------------------------------------------- one central spin
xs = np.linspace(-20, 20, 401)
P = Plot((-20, 20), (-1.1, 1.1), xlabel=r"field $x$ of the outer spins (units of $J$)", ylabel=r"$x/\sqrt{x^2+h^2}$",
         xticks=[-20, -10, 0, 10, 20], yticks=[-1, -0.5, 0, 0.5, 1])
for h, c in ((0.3, "static"), (2.0, "green"), (8.0, "orange")):
    P.line(xs, xs / np.sqrt(xs ** 2 + h ** 2), c, "thick", label="$h=%s\\,J$" % ("%g" % h))
save("axis", P, legend_at="nw")

xs = np.linspace(-14, 14, 701)
P = Plot((-14, 14), (0, 1.5), xlabel=r"field $x'$ of the other $n-2$ outer spins (units of $J$)",
         ylabel=r"change $\frac14\|\Delta W\|_2^2$", xticks=[-12, -8, -4, 0, 4, 8, 12], yticks=[0, 0.25, 0.5, 0.75, 1])
P.line(xs, changes(static(X, Z, 1.0), xs), "static", "thick", label=r"constant field $J$")
P.line(xs, changes(pulsed(np.pi / 2), xs), "pulse", "thick", label=r"one pulse, $Jt=\pi/2$")
P.line(xs, changes(pulsed(1.0), xs), "pulse", "dashed", label=r"one pulse, $Jt=1$")
save("change", P, legend_at="nw")

# ---------------------------------------------------------------- the main comparison
ns = even(logspace(4, 8192, 28))
stat = {h: [size_uniform(h * X, Z, int(m), 1.0, 1.0) for m in ns] for h in (0.3, 1.0, 4.0)}
kick = [size_of(pulsed(np.pi / 2), int(m)) for m in ns]
P = Plot((4, 8192), (1, 10000), xlog=True, ylog=True, h=6.6, xlabel=r"number of outer spins $n$",
         ylabel=r"size $\mathsf N(X_a(t))$", xticks=[4, 16, 64, 256, 1024, 8192], yticks=[1, 10, 100, 1000, 10000])
P.line(ns, kick, "pulse", "thick", label=r"one pulse, $t=\pi/2J$")
for (h, c) in ((0.3, "green"), (1.0, "static"), (4.0, "orange")):
    P.line(ns, stat[h], c, "thick", label=r"constant field $%g\,J$, $t=1/J$" % h)
P.line(ns, np.sqrt(ns), "grey", "densely dotted,thick", label=r"$\sqrt n$")
save("main", P, legend_at="nw")
note("size/sqrt(n) at n=8192, t=1, h=0.3,1,4:", [round(stat[h][-1] / np.sqrt(ns[-1]), 4) for h in stat])
note("pulse size at n=8192:", round(kick[-1], 3))

P = Plot((0.03, 100), (0, 2.0), xlog=True, xlabel=r"field on the central spin $h/J$",
         ylabel=r"$\mathsf N/\sqrt n$ at $t=1/J$", xticks=[0.03, 0.1, 0.3, 1, 3, 10, 30, 100],
         yticks=[0, 0.5, 1, 1.5, 2])
hs = np.exp(np.linspace(np.log(0.03), np.log(100), 60))
for m, c in ((64, "grey"), (256, "green"), (1024, "static")):
    vals = [size_uniform(h * X, Z, m, 1.0, 1.0) / np.sqrt(m) for h in hs]
    note("strength sweep n=%d: largest size/sqrt n" % m, round(float(max(vals)), 3), "at h =", round(float(hs[int(np.argmax(vals))]), 2))
    P.line(hs, vals, c, "thick", label="$n=%d$" % m)
save("strength", P, legend_at="nw")

ts = np.linspace(0, 6, 241)
P = Plot((0, 6), (0, 150), xlabel=r"time $Jt$", ylabel=r"size, $n=100$", xticks=[0, 1, 2, 3, 4, 5, 6],
         yticks=[0, 25, 50, 75, 100])
P.line(ts, [1 + 99 * np.sin(t) ** 4 for t in ts], "pulse", "thick", label="one pulse at $t/2$")
for h, c in ((1.0, "static"), (10.0, "orange")):
    P.line(ts, [size_uniform(h * X, Z, 100, 1.0, t) if t > 0 else 1 for t in ts], c, "thick",
           label=r"constant field $%g\,J$" % h)
save("time", P, legend_at="nw")

# ---------------------------------------------------------------- kick angle and finite strength
al = np.linspace(0, np.pi, 91)
P = Plot((0, np.pi), (0, 1.05), xlabel=r"angle $\alpha$ of the single pulse", ylabel=r"$\mathsf N/n$, $n=400$",
         xticks=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi],
         xticklabels=[r"$0$", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"], yticks=[0, 0.25, 0.5, 0.75, 1])
for t, c, lab in ((np.pi / 2, "pulse", r"$Jt=\pi/2$"), (1.0, "orange", r"$Jt=1$"), (0.6, "green", r"$Jt=0.6$")):
    P.line(al, [size_of(pulsed(t, alpha=a), 400) / 400 for a in al], c, "thick", label=lab)
save("angle", P, legend_at="nw")

rat = np.exp(np.linspace(np.log(0.002), np.log(10), 50))
P = Plot((0.002, 10), (0, 1.05), xlog=True, xlabel=r"pulse strength $h/nJ$", ylabel=r"$\mathsf N/n$ at $Jt=\pi/2$",
         xticks=[0.002, 0.01, 0.1, 1, 10], yticks=[0, 0.25, 0.5, 0.75, 1])
for m, c in ((64, "grey"), (256, "green"), (1024, "static"), (4096, "pulse")):
    P.line(rat, [size_of(pulsed(np.pi / 2, h=r * m), m) / m for r in rat], c, "thick", label="$n=%d$" % m)
save("finite", P, legend_at="se")
for r in (0.01, 0.1, 1.0):
    note("finite pulse h/nJ=%g, n=4096: size/n =" % r, round(size_of(pulsed(np.pi / 2, h=r * 4096), 4096) / 4096, 5))

# ---------------------------------------------------------------- a central system with four levels
rng = np.random.default_rng(11)
K4 = random_hermitian(4, 5.0, rng)
M4 = np.diag([1.0, 0.4, -0.3, -1.0]).astype(complex)
xs = np.linspace(-12, 12, 481)
E = np.linalg.eigvalsh(K4[None] + xs[:, None, None] * M4[None])
P = Plot((-12, 12), (-15, 15), xlabel=r"field $x$", ylabel=r"eigenvalues of $K+xM$",
         xticks=[-12, -8, -4, 0, 4, 8, 12], yticks=[-12, -6, 0, 6, 12])
for i, c in enumerate(("static", "green", "orange", "violet")):
    P.line(xs, E[:, i], c, "thick")
save("levels", P)


def time_average(K, M, x, t):
    w, v = np.linalg.eigh(K[None] + x[:, None, None] * M[None])
    u = t * (w[:, :, None] - w[:, None, :])
    safe = np.where(np.abs(u) < 1e-9, 1.0, u)
    phi = np.where(np.abs(u) < 1e-9, 1.0, (np.exp(-1j * safe) - 1) / (-1j * safe))
    return v @ (phi * (dag(v) @ M[None] @ v)) @ dag(v)


A = time_average(K4, M4, xs, 1.0)
P = Plot((-12, 12), (-1.1, 1.1), xlabel=r"field $x$", ylabel=r"entries of $\bar A_t(x)$, $t=1$",
         xticks=[-12, -8, -4, 0, 4, 8, 12], yticks=[-1, -0.5, 0, 0.5, 1])
P.line(xs, A[:, 0, 0].real, "static", "thick", label=r"$(1,1)$ entry")
P.line(xs, A[:, 1, 1].real, "green", "thick", label=r"$(2,2)$ entry")
P.line(xs, A[:, 0, 1].real, "orange", "thick", label=r"real part of $(1,2)$")
save("average", P, legend_at="se")
fine = np.linspace(-4000, 4000, 160001)
A = time_average(K4, M4, fine, 1.0)
tv = float(np.sum(np.linalg.norm(np.diff(A, axis=0), ord=2, axis=(1, 2))))
note("total variation of the time average on [-4000,4000] (t=1):", round(tv, 3))
Rs = [10, 40, 160, 640, 4000]
note("same on [-R,R] for R =", Rs, [round(float(np.sum(np.linalg.norm(np.diff(A[np.abs(fine) <= R], axis=0), ord=2, axis=(1, 2)))), 3) for R in Rs])

us = np.linspace(-20, 20, 801)
safe = np.where(np.abs(us) < 1e-9, 1.0, us)
phi = np.where(np.abs(us) < 1e-9, 1.0, np.abs((np.exp(-1j * safe) - 1) / safe))
s = np.linspace(0, 1, 2001)
dphi = np.abs(np.trapezoid(s[None, :] * np.exp(-1j * np.outer(us, s)), s, axis=1))
P = Plot((-20, 20), (0, 1.15), xlabel=r"$u=t(E_i-E_j)$", ylabel="size of $\\varphi$ and $\\varphi'$",
         xticks=[-20, -10, 0, 10, 20], yticks=[0, 0.25, 0.5, 0.75, 1])
P.line(us, phi, "static", "thick", label=r"$|\varphi(u)|$")
P.line(us, dphi, "green", "thick", label=r"$|\varphi'(u)|$")
P.line(us, np.minimum(0.5, 2 / np.maximum(np.abs(us), 1e-9)), "grey", "dashed", label=r"$\min(\frac12,2/|u|)$")
save("phi", P, legend_at="nw")

xs = np.linspace(-14, 14, 701)
P = Plot((-14, 14), (0, 1.0), xlabel=r"field $x'$", ylabel=r"change $\frac14\|\Delta W\|_2^2$",
         xticks=[-12, -8, -4, 0, 4, 8, 12], yticks=[0, 0.25, 0.5, 0.75, 1])
P.line(xs, changes(static(K4, M4, 1.0), xs), "static", "thick", label=r"$D=4$, $t=1/J$")
P.line(xs, changes(static(K4, M4, 6.0), xs), "orange", "thick", label=r"$D=4$, $t=6/J$")
save("change4", P, legend_at="nw")

ns = even(logspace(16, 4096, 14))
P = Plot((16, 4096), (1, 200), xlog=True, ylog=True, xlabel=r"$n$", ylabel=r"largest size found, $t=1/J$",
         xticks=[16, 64, 256, 1024, 4096], yticks=[1, 3, 10, 30, 100])
ratios = []
for D, c in ((2, "static"), (4, "green"), (6, "orange")):
    M = np.diag(np.linspace(-1, 1, D)).astype(complex)
    best = np.zeros(len(ns))
    r = np.random.default_rng(100 + D)
    for trial in range(80):
        K = random_hermitian(D, 10 ** r.uniform(-0.5, 2.0), r)
        vals = [size_uniform(K, M, int(m), 1.0, 1.0) for m in ns]
        best = np.maximum(best, vals)
        ratios.append((D, vals[-1] / np.sqrt(ns[-1])))
    P.line(ns, best, c, "thick", label="$D=%d$" % D)
    note("D=%d largest size/sqrt n at n=%d:" % (D, ns[-1]), round(float(best[-1] / np.sqrt(ns[-1])), 4))
P.line(ns, np.sqrt(ns), "grey", "densely dotted,thick", label=r"$\sqrt n$")
save("largest", P, legend_at="nw")

edges = np.linspace(0, 1.4, 29)
mid = (edges[1:] + edges[:-1]) / 2
P = Plot((0, 1.4), (0, 62), xlabel=r"$\mathsf N/\sqrt n$ at $n=4096$", ylabel="number of choices of $K$ (of 80)",
         xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4], yticks=[0, 20, 40, 60])
for D, c, off in ((2, "static", -0.013), (4, "green", 0.0), (6, "orange", 0.013)):
    hist = np.histogram([v for d, v in ratios if d == D], edges)[0]
    P.bars(mid + off, hist, 0.012, c, label="$D=%d$" % D)
save("histogram", P, legend_at="ne")

# ---------------------------------------------------------------- unequal couplings
rng = np.random.default_rng(3)
m = 14
c = rng.uniform(0.25, 1.0, m)
c[0] = 1.0


def weights_unequal(Ufun_of_shift, c, a):
    out = []
    for b in range(len(c)):
        if b == a:
            continue
        rest = [i for i in range(len(c)) if i not in (a, b)]
        signs = 1 - 2 * ((np.arange(2 ** len(rest))[:, None] >> np.arange(len(rest))) & 1)
        x = signs @ c[rest]
        d = (dag(Ufun_of_shift(x + c[b] - c[a])) @ Ufun_of_shift(x + c[b] + c[a])
             - dag(Ufun_of_shift(x - c[b] - c[a])) @ Ufun_of_shift(x - c[b] + c[a]))
        out.append((c[b], float(np.mean(np.sum(np.abs(d) ** 2, axis=(1, 2)) / d.shape[1])) / 4))
    return out


ws = weights_unequal(static(X, Z, np.pi / 2), c, 0)
wp = weights_unequal(pulsed(np.pi / 2), c, 0)
P = Plot((0.2, 1.05), (0, 1.1), xlabel=r"coupling $c_b/J$ of spin $b$", ylabel=r"weight on spin $b$",
         xticks=[0.25, 0.5, 0.75, 1.0], yticks=[0, 0.25, 0.5, 0.75, 1])
P.dots([v[0] for v in wp], [v[1] for v in wp], "pulse", 2.0, label="one pulse")
P.dots([v[0] for v in ws], [v[1] for v in ws], "static", 2.0, label="constant field $J$")
cs = np.linspace(0.2, 1.05, 80)
P.line(cs, np.sin(np.pi / 2 * cs) ** 2 * np.sin(np.pi / 2) ** 2, "pulse", "dashed",
       label=r"$\sin^2(c_aT)\sin^2(c_bT)$")
save("unequal", P, legend_at="nw")
note("unequal couplings n=14: max |pulse weight - product formula|:",
     max(abs(v - np.sin(np.pi / 2 * cb) ** 2 * np.sin(np.pi / 2 * c[0]) ** 2) for cb, v in wp))


# ---------------------------------------------------------------- several groups
def size_groups(K, Ms, m, t):
    """r groups of m outer spins each, spin a in group 0, all couplings 1."""
    r, D = len(Ms), K.shape[0]

    def Uv(x):
        H = K[None] + sum(x[:, g, None, None] * Ms[g][None] for g in range(r))
        w, v = np.linalg.eigh(H)
        return (v * np.exp(-1j * t * w)[:, None, :]) @ dag(v)

    total = 1.0
    for h in range(r):
        counts = [m - (g == 0) - (g == h) for g in range(r)]
        mult = m - (h == 0)
        axes = [2 * np.arange(k + 1) - k for k in counts]
        grid = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1).astype(float)
        probs = 1.0
        for k in counts:
            probs = np.multiply.outer(probs, binomial_law(k)).ravel() if np.ndim(probs) else binomial_law(k)
        ea, eb = np.eye(r)[0], np.eye(r)[h]
        acc = 0.0
        for s0 in range(0, len(grid), 20000):
            x = grid[s0:s0 + 20000]
            d = dag(Uv(x + eb - ea)) @ Uv(x + eb + ea) - dag(Uv(x - eb - ea)) @ Uv(x - eb + ea)
            acc += float(probs[s0:s0 + 20000] @ (np.sum(np.abs(d) ** 2, axis=(1, 2)) / D)) / 4
        total += mult * acc
    return total


rng = np.random.default_rng(5)
K = random_hermitian(4, 1.5, rng)
Ms = [random_hermitian(4, 1.0, rng) for _ in range(3)]
P = Plot((8, 128), (1, 40), xlog=True, ylog=True, xlabel=r"number of outer spins $n$",
         ylabel=r"size at $t=1/J$", xticks=[8, 16, 32, 64, 128], yticks=[1, 3, 10, 30])
for r, col, sizes in ((1, "static", (8, 16, 32, 64, 128)), (2, "green", (4, 8, 16, 32, 64)),
                      (3, "orange", (3, 6, 12, 24, 40))):
    vals = [size_groups(K, Ms[:r], mm, 1.0) for mm in sizes]
    P.line([r * mm for mm in sizes], vals, col, "thick", label="$r=%d$ coupling operators" % r)
    note("groups r=%d sizes" % r, [r * mm for mm in sizes], [round(v, 3) for v in vals])
P.line([8, 128], [np.sqrt(8), np.sqrt(128)], "grey", "densely dotted,thick", label=r"$\sqrt n$")
save("groups", P, legend_at="nw")


# ---------------------------------------------------------------- time to reach a quarter of the spins
def first_time(Ufun_of_t, m, level, ts):
    for t in ts:
        if size_of(Ufun_of_t(t), m) >= level:
            return t
    return None


ns = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
ts = np.exp(np.linspace(np.log(0.2), np.log(20000), 1400))
P = Plot((8, 256), (0.3, 1000), xlog=True, ylog=True, xlabel=r"$n$", ylabel=r"first $Jt$ with $\mathsf N\ge n/4$",
         xticks=[8, 16, 32, 64, 128, 256], yticks=[0.3, 1, 3, 10, 30, 100, 300, 1000])
for h, col in ((1.0, "static"), (4.0, "orange")):
    got = [(m, first_time(lambda t: static(h * X, Z, t), m, m / 4, ts)) for m in ns]
    note("first time size >= n/4, constant field", h, [(m, None if t is None else round(float(t), 2)) for m, t in got])
    got = [(m, t) for m, t in got if t is not None]
    P.line([m for m, _ in got], [t for _, t in got], col, "thick", label=r"constant field $%g\,J$" % h)
got = [(m, first_time(pulsed, m, m / 4, ts)) for m in ns]
P.line([m for m, _ in got], [t for _, t in got], "pulse", "thick", label="one pulse")
P.line(ns, 0.3 * np.sqrt(ns), "grey", "densely dotted,thick", label=r"$0.3\sqrt n$")
save("quarter", P, legend_at="nw")

# ---------------------------------------------------------------- a nine-spin experiment
ts = np.linspace(0, np.pi, 121)
P = Plot((0, np.pi), (0, 9.6), xlabel=r"time $Jt$", ylabel=r"size, $n=9$",
         xticks=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi],
         xticklabels=[r"$0$", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"], yticks=[0, 3, 6, 9])
P.line(ts, [1 + 8 * np.sin(t) ** 4 for t in ts], "pulse", "thick", label="one pulse at $t/2$")
for h, col in ((1.0, "static"), (3.0, "green"), (10.0, "orange")):
    vals = [size_uniform(h * X, Z, 9, 1.0, t) if t > 0 else 1 for t in ts]
    P.line(ts, vals, col, "thick", label=r"constant field $%g\,J$" % h)
    note("n=9 largest size over Jt<=pi, field", h, round(max(vals), 3))
save("nine", P, legend_at="nw")

with open("numbers.txt", "w", newline="\n") as f:
    f.write("\n".join(NOTES) + "\n")
