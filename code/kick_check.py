# One pulse on the centre of a star: exact size of a bath operator.
# H = J Z0 sum_a Z_a, with a pi/2 pulse about Y on the centre at time t/2.
# Claim: N(X_a(t)) = 1 + (n-1) sin^4(Jt) + w0, where w0 in [0,1] is the weight of a
# non-identity operator on the centre. Also a square pulse of strength h.
import numpy as np

I = np.eye(2)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)


def kron(ops):
    out = np.eye(1)
    for o in ops:
        out = np.kron(out, o)
    return out


def site(op, k, m):
    return kron([op if j == k else I for j in range(m)])


def expm_h(H, s):
    w, v = np.linalg.eigh(H)
    return (v * np.exp(-1j * s * w)) @ v.conj().T


def weights(O, m):
    """Probability that each site carries a non-identity Pauli in O (O unitary)."""
    d = 2 ** m
    out = []
    for k in range(m):
        # weight of identity on site k = |partial average|^2
        T = O.reshape(2 ** k, 2, 2 ** (m - k - 1), 2 ** k, 2, 2 ** (m - k - 1))
        half = (T[:, 0, :, :, 0, :] + T[:, 1, :, :, 1, :]) / 2
        identity = 2 * np.sum(np.abs(half) ** 2) / d
        out.append(1 - identity)
    return np.array(out)


def run(n, J, t, h=None):
    m = n + 1  # site 0 is the centre
    H0 = J * sum(site(Z, 0, m) @ site(Z, a, m) for a in range(1, m))
    half = expm_h(H0, t / 2)
    if h is None:
        pulse = expm_h(site(Y, 0, m), np.pi / 4)
    else:
        pulse = expm_h(H0 + h * site(Y, 0, m), np.pi / (4 * h))
    U = half @ pulse @ half
    O = U.conj().T @ site(X, 1, m) @ U
    return weights(O, m)


if __name__ == "__main__":
    J = 1.0
    worst = 0.0
    for n in (2, 4, 6, 8):
        for t in (0.2, 0.7, 1.1, np.pi / 2):
            w = run(n, J, t)
            predicted_bath = 1 + (n - 1) * np.sin(J * t) ** 4
            err = abs(w[1:].sum() - predicted_bath)
            worst = max(worst, err)
            assert abs(w[1] - 1) < 1e-10
    print("ideal pulse: largest error in the bath size formula", worst)
    assert worst < 1e-10
    n, t = 6, np.pi / 2
    for h in (10.0, 100.0, 1000.0):
        w = run(n, J, t, h)
        print("square pulse h =", h, "bath size", round(float(w[1:].sum()), 5), "of", n)
    w = run(n, J, t)
    print("ideal, t = pi/2J: weights", np.round(w, 8))
