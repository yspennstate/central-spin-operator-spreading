"""Size over sqrt(n) L for a clock much smaller than sqrt(n) pulse widths: is it of order one?"""
from clock import weight

lines = []
for n in (256, 1024, 4096):
    for L in (4, 8, 16):
        w, mass = weight(n, 6 * L, L, cut=3.5)
        lines.append("n=%d L=%d D=%d weight %.4f  size/(sqrt(n) L) %.3f" % (n, L, 6 * L, w, n * w / (n ** 0.5 * L)))
        print(lines[-1], flush=True)
open("small_clock_numbers.txt", "w", newline="\n").write("\n".join(lines) + "\n")
