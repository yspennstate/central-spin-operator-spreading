"""Total Fubini-Study length of the eigenvector curves of A + x M over the whole line, against pi D(D-1)/sqrt 2."""
import numpy as np


def total_length(A, M, points=200001, scale=1.0):
    """x = scale * tan(theta); eigenvectors are followed in the sorted order (no exact crossings for generic A, M)."""
    theta = np.linspace(-np.pi / 2, np.pi / 2, points)[1:-1]
    total, prev = 0.0, None
    for start in range(0, len(theta), 20000):
        th = theta[start:start + 20000]
        # (cos th) A + scale (sin th) M has the eigenvectors of A + x M and stays bounded
        H = np.cos(th)[:, None, None] * A + scale * np.sin(th)[:, None, None] * M
        V = np.linalg.eigh(H)[1]
        if prev is not None:
            V = np.concatenate((prev, V))
        overlap = np.abs(np.einsum("nij,nij->nj", V[:-1].conj(), V[1:]))
        total += float(np.arccos(np.clip(overlap, -1, 1)).sum())
        prev = V[-1:]
    return total


def random_pencil(D, rng):
    def h():
        z = rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D))
        h_ = (z + z.conj().T) / 2
        return h_ / np.linalg.norm(h_, 2)
    return h(), h()


def grid_pencil(m, g=0.05):
    """two bundles of parallel levels with slopes +1 and -1: all m^2 pairs meet, at different x."""
    a = np.array([3.0 * m * j for j in range(m)])
    b = np.array([3.0 * k for k in range(m)])
    A = np.diag(np.concatenate((a, b))).astype(complex)
    A[:m, m:] = g
    A[m:, :m] = g
    return A, np.diag(np.concatenate((np.ones(m), -np.ones(m)))).astype(complex)


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    lines = []
    bound = lambda D: np.pi * D * (D - 1) / np.sqrt(2)
    for D in (2, 3, 4, 6, 8, 12):
        best = max(total_length(*random_pencil(D, rng), points=40001) for _ in range(5))
        lines.append("random D=%d largest of 5: %.3f bound %.3f ratio %.3f" % (D, best, bound(D), best / bound(D)))
        print(lines[-1], flush=True)
    for m in (1, 2, 3, 4, 6):
        L = total_length(*grid_pencil(m), points=400001, scale=10.0 * m * m)
        lines.append("grid D=%d: %.3f bound %.3f ratio %.3f, pi m^2 = %.3f" % (2 * m, L, bound(2 * m), L / bound(2 * m), np.pi * m * m))
        print(lines[-1], flush=True)
    open("length_numbers.txt", "w", newline="\n").write("\n".join(lines) + "\n")
