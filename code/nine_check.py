"""n = 9: size of a constant field h X (tilted) against the pulse, from the same size_uniform as the figure."""
import numpy as np
from sectors import size_uniform
from tikzplot import Plot  # noqa: F401  (figures.py imports it; not needed here)

X = np.array([[0, 1], [1, 0]], complex)
Z = np.array([[1, 0], [0, -1]], complex)

hs = np.concatenate([np.linspace(0.1, 20, 400), np.linspace(20, 200, 91)])
for T, name in ((np.pi / 2, "Jt = pi/2"), (np.pi, "Jt = pi")):
    best = max(((size_uniform(h * X, Z, 9, 1.0, T), h) for h in hs))
    print(name, "max over h in [0.1,200]: %.3f at h = %.2f" % best)
# largest over a time window as well, for a few fields
for h in (1.0, 1.3, 3.0, 3.6, 8.0, 20.0):
    for Tmax in (np.pi, 20.0):
        ts = np.linspace(0.02, Tmax, 2000)
        v = [size_uniform(h * X, Z, 9, 1.0, t) for t in ts]
        i = int(np.argmax(v))
        print("h=%g, Jt<=%.2f: max %.3f at Jt=%.2f" % (h, Tmax, v[i], ts[i]))
print("pulse at Jt = pi/2:", 1 + 8 * np.sin(np.pi / 2) ** 4)
