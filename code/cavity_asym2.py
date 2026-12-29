import numpy as np
from cavity_check import evolve

for s in (1, -1):
    for t in (0.3, 0.7, 2.5, 5.0, -0.7):
        for g in (1e3, 1e6):
            x = np.round(3 * g ** (2 / 3)) + np.arange(0, 12, 2.0)
            out = []
            for xx in (x, x + 2):
                th, be = evolve(xx + s, t, g, 0 * xx, 0j * xx)
                th, be = evolve(xx - s, -t, g, th, be)
                out.append((th, be))
            (th1, b1), (th2, b2) = out
            ov = np.exp(1j * (th2 - th1) - 0.5 * np.abs(b1) ** 2 - 0.5 * np.abs(b2) ** 2 + np.conj(b1) * b2)
            pred = s * 4 * g ** 2 / x ** 3 * (2 * t + np.sin(2 * t) + 2 * np.sin(t) * np.cos((x + 1 + s) * t))
            print("s=%+d t=%+.2f g=%.0e err %.1e (phase %.2f)" % (s, t, g, np.max(np.abs(np.angle(ov * np.exp(-1j * pred)))), np.max(np.abs(pred))))
