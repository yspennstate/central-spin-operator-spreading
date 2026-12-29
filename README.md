# Operator spreading through a central system

Yitzchak Shmalo

[Paper (PDF)](central-spin-operator-spreading.pdf)

A quantum system is coupled to n spins one half through their z components. On how many of them does
the operator X_a(t) of one outer spin act at times of order one over the coupling?

- For a static Hamiltonian with a central system of dimension D and a bounded number of coupling
  operators, at most about D sqrt(n) log n, however strong the central Hamiltonian is. For D up to
  sqrt(n) this is sharp up to logarithms.
- One pi/2 pulse on a central spin reaches all n. So does, to order n, a static two-body Hamiltonian
  with a chain on the central spin.
- A driven cavity reaches order min(n, sqrt(n) (F/J)^(2/3)) spins at drive strength F.

The assumption that the couplings to the outer spins commute is essential to the method.

## Files

- `central-spin-operator-spreading.tex` and `figs/`: the source of the paper.
- `code/`: programs that compute the sizes, check them against direct computation and draw the figures.
  No proof depends on them.

## Running the code

Python 3 with numpy. From this folder, `python code/figures.py` computes the plotted numbers and writes
`figs/*.tex` and `numbers.txt`; `code/check.py` compares the formulas with direct computation on small
systems. The other programs check single statements; each begins with a description.

Build the paper with `pdflatex central-spin-operator-spreading.tex`, three times.
