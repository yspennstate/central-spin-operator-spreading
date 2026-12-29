"""Weight per spin with the constant 'clock' Hamiltonian, against K / sqrt n; writes figs/clock.tex."""
import numpy as np
from clock import weight
from tikzplot import Plot

P = Plot((0.5, 8), (0, 0.45), xlog=True, xlabel=r"pulse degree $L$ divided by $\sqrt n$",
         ylabel=r"weight per outer spin", xticks=[0.5, 1, 2, 4, 8], yticks=[0, 0.1, 0.2, 0.3, 0.4])
lines = []
for n, col, ratios in ((64, "grey", (0.5, 1, 2, 4, 8)), (256, "green", (0.5, 1, 2, 4, 8)),
                       (1024, "static", (0.5, 1, 2, 4))):
    vals = []
    for r in ratios:
        K = int(round(r * n ** 0.5))
        D = max(64, int(round(3.5 * K)))
        w, mass = weight(n, D, K, cut=3.5)
        vals.append(w)
        lines.append("n=%d K=%d D=%d weight %.4f mass %.5f" % (n, K, D, w, mass))
        print(lines[-1], flush=True)
    P.line(ratios, vals, col, "thick", label="$n=%d$" % n)
    P.dots(ratios, vals, col, 1.6)
P.line([0.5, 8], [0.375, 0.375], "pulse", "dashed", label=r"$3/8$")
open("figs/clock.tex", "w", newline="\n").write(P.render(legend_at="se"))
open("clock_numbers.txt", "w", newline="\n").write("\n".join(lines) + "\n")
