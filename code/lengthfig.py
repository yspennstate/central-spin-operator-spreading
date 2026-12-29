"""Figure: total eigenvector length over D^2, random pencils and the two-bundle pencil, against the bound."""
import numpy as np
from length_check import total_length, random_pencil, grid_pencil
from math import lgamma
from tikzplot import Plot

rng = np.random.default_rng(11)
Ds = [2, 4, 6, 8, 12, 16]
rand = [max(total_length(*random_pencil(D, rng), points=40001) for _ in range(5)) / D ** 2 for D in Ds]
grid = [total_length(*grid_pencil(D // 2), points=400001, scale=2.5 * D * D) / D ** 2 for D in Ds]
for D, r, g in zip(Ds, rand, grid):
    print("D=%d random %.3f bundles %.3f" % (D, r, g), flush=True)
P = Plot((2, 16), (0, 3.4), xlabel=r"dimension $D$", ylabel=r"total length divided by $D^2$",
         xticks=[2, 4, 8, 12, 16], yticks=[0, 0.5, 1, 1.5, 2, 2.5])
P.line(Ds, grid, "static", "thick", label="two bundles of levels")
P.dots(Ds, grid, "static", 1.6)
P.line(Ds, rand, "green", "thick", label="random pencils, largest of five")
P.dots(Ds, rand, "green", 1.6)
P.line(Ds, [2 * D * np.exp(2 * (lgamma(D - 0.5) - lgamma(D - 1))) / D ** 2 for D in Ds], "pulse", "dashed", label="bound of the lemma")
P.line([2, 16], [np.pi / 4, np.pi / 4], "grey", "dashed", label=r"$\pi/4$")
open("figs/length.tex", "w", newline="\n").write(P.render(legend_at=(5.4, 5.3)))
