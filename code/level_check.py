"""Eigenvector lengths branch by branch.

1) Weakly coupled line arrangements: total length against pi D(D-1)/2, and the length of branch j against
   pi/2 times the number of vertices on the j-th level of the arrangement.
2) Hill climb for the longest ground-state path of a 3x3 and 4x4 pencil (is it pi/2 (D-1)?).
The chord sum on a grid is never larger than the true length.
"""
import numpy as np

THETA = np.linspace(-np.pi / 2, np.pi / 2, 4001)[1:-1]


def branch_lengths(A, M, theta=THETA, scale=1.0):
    H = np.cos(theta)[:, None, None] * A + scale * np.sin(theta)[:, None, None] * M
    V = np.linalg.eigh(H)[1]
    ov = np.abs(np.einsum("nij,nij->nj", V[:-1].conj(), V[1:]))
    return np.arccos(np.clip(ov, -1, 1)).sum(axis=0)


def level_vertices(a, b):
    """number of vertices on each level of the lines y = a + b x."""
    D = len(a)
    count = np.zeros(D, int)
    for i in range(D):
        for k in range(i + 1, D):
            x = (a[k] - a[i]) / (b[i] - b[k])
            y = a + b * x
            below = int((y < a[i] + b[i] * x - 1e-9).sum())
            count[below] += 1
            count[below + 1] += 1
    return count


rng = np.random.default_rng(3)
fine = np.linspace(-np.pi / 2, np.pi / 2, 200001)[1:-1]
for D in (3, 5, 8):
    a, b = rng.uniform(-3, 3, D), np.linspace(-1, 1, D)
    C = rng.standard_normal((D, D))
    C = (C + C.T) * 0.002
    np.fill_diagonal(C, 0)
    L = branch_lengths(np.diag(a) + C, np.diag(b), fine, scale=4.0)
    n = level_vertices(a, b)
    print("D=%d total/(pi D(D-1)/2) = %.4f; branch/(pi/2) %s; level vertices %s"
          % (D, L.sum() / (np.pi * D * (D - 1) / 2), np.round(L / (np.pi / 2), 3).tolist(), n.tolist()), flush=True)


def unpack(p, D, cplx):
    half = len(p) // 2
    out = []
    for q in (p[:half], p[half:]):
        X = q[:D * D].reshape(D, D)
        if cplx:
            X = X + 1j * q[D * D:].reshape(D, D)
        out.append((X + X.conj().T) / 2)
    return out


for D in (3, 4):
    for cplx in (False, True):
        best_g = best_t = 0.0
        for restart in range(6):
            for target in ("ground", "total"):
                p = rng.standard_normal((4 if cplx else 2) * D * D)
                val, step = 0.0, 0.5
                for it in range(700):
                    q = p + step * rng.standard_normal(p.shape) * (rng.random(p.shape) < 0.3)
                    L = branch_lengths(*unpack(q, D, cplx))
                    w = L[0] if target == "ground" else L.sum()
                    if w > val:
                        p, val = q / np.abs(q).max() * 3, w
                    elif it % 50 == 49:
                        step *= 0.8
                if target == "ground":
                    best_g = max(best_g, val)
                else:
                    best_t = max(best_t, val)
        print("D=%d %s: longest ground path / (pi/2 (D-1)) = %.4f; longest total / (pi D(D-1)/2) = %.4f"
              % (D, "complex" if cplx else "real", best_g / (np.pi / 2 * (D - 1)), best_t / (np.pi * D * (D - 1) / 2)), flush=True)
