"""Figures for the driven cavity: weight against the sector, size against n, size against the drive."""
import math

import numpy as np

from tikzplot import Plot  # noqa: E402
from cavity_check import echo, size  # noqa: E402

t = 0.7


def weight(x0, g):
    th1, b1 = echo(x0 + 1, t, g)
    th2, b2 = echo(x0 - 1, t, g)
    ov = np.exp(1j * (th2 - th1) - 0.5 * np.abs(b1) ** 2 - 0.5 * np.abs(b2) ** 2 + np.conj(b1) * b2)
    return 0.5 * (1 - ov.real)


# weight against the sector
g = 1.0e5
scale = g ** (2.0 / 3)
x0 = np.unique(2 * np.round(scale * np.logspace(math.log10(0.12), math.log10(8), 700) / 2) + 1).astype(float)
w = weight(x0, g)
P = Plot((0.12, 8), (1e-4, 2), xlog=True, ylog=True, xlabel=r"$x/(F/J)^{2/3}$", ylabel=r"weight",
         xticks=[0.25, 0.5, 1, 2, 4, 8], yticks=[1e-3, 1e-2, 1e-1, 1])
P.dots(x0 / scale, np.maximum(w, 1e-4), "static", 0.8, label=r"exact, $F=10^5J$")
s = x0 / scale
C = (2 * t + math.sin(2 * t) + 2 * math.sin(t)) * 4
env = np.minimum(1.0, 0.25 * (C / s ** 3) ** 2)
P.line(s, env, "grey", "thick,dashed", label=r"$\frac14\Theta_{\max}^2$")
open("figs/cavity_window.tex", "w", newline="\n").write(P.render(legend_at="sw"))

# size against n
ns = [int(10 ** (3 + k / 2)) | 1 for k in range(9)]
P = Plot((1e3, 1e7), (1, 2e7), xlog=True, ylog=True, xlabel=r"$n$", ylabel=r"$\mathsf N(X_a(t))$",
         xticks=[1e3, 1e4, 1e5, 1e6, 1e7], yticks=[1, 1e2, 1e4, 1e6])
for gam, col, lab in ((0.0, "static", r"$F=J$"), (0.25, "green", r"$F=Jn^{1/4}$"), (0.5, "orange", r"$F=Jn^{1/2}$"),
                      (0.75, "pulse", r"$F=Jn^{3/4}$")):
    vals = [size(n, n ** gam, t) for n in ns]
    P.line(ns, vals, col, "very thick", label=lab)
    P.line(ns, [vals[-1] * (n / ns[-1]) ** (0.5 + 2 * gam / 3) for n in ns], "black", "thin,dashed")
open("figs/cavity_size.tex", "w", newline="\n").write(P.render(legend_at="nw"))

# size against the drive
P = Plot((2, 3e4), (0, 1.6), xlog=True, xlabel=r"$F/J$", ylabel=r"$\mathsf N/(\sqrt n\,(F/J)^{2/3})$",
         xticks=[10, 100, 1000, 10000], yticks=[0, 0.5, 1, 1.5])
gs = np.logspace(math.log10(3), math.log10(2e4), 60)
for n, col, lab in ((10 ** 5 + 1, "static", r"$n=10^5$"), (10 ** 6 + 1, "orange", r"$n=10^6$"),
                    (10 ** 7 + 1, "pulse", r"$n=10^7$")):
    vals = [size(n, float(v), t) / (math.sqrt(n) * v ** (2 / 3)) for v in gs]
    P.line(gs, vals, col, "thick", label=lab)
    print(lab, "range of ratio %.3f %.3f" % (min(vals), max(vals)))
open("figs/cavity_ratio.tex", "w", newline="\n").write(P.render(legend_at="ne"))
print("window weights: mean inside s<1: %.3f, max above s=4: %.2e" % (w[s < 1].mean(), w[s > 4].max()))
