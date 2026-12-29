import numpy as np
from cavity_check import echo

for t in (0.3, 0.7, np.pi / 2, 2.5, 5.0):
    for g in (1e3, 1e6):
        x0 = np.round(3 * g ** (2 / 3))
        x = x0 + np.arange(0, 12, 2.0)
        th1, b1 = echo(x, t, g)
        th2, b2 = echo(x + 2, t, g)
        ov = np.exp(1j * (th2 - th1) - 0.5 * np.abs(b1) ** 2 - 0.5 * np.abs(b2) ** 2 + np.conj(b1) * b2)
        pred = -4 * g ** 2 / x ** 3 * (2 * t + np.sin(2 * t) + 2 * np.sin(t) * np.cos(x * t))
        err = np.max(np.abs(np.angle(ov * np.exp(-1j * pred))))
        print("t=%.3f g=%.0e max|phase-formula|=%.2e max|phase|=%.3f |dbeta|max=%.3g" %
              (t, g, err, np.max(np.abs(pred)), np.max(np.abs(b2 - b1))))
