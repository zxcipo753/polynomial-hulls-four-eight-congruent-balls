# Polynomial hulls of four and eight congruent balls

Peiwei Wu and Qian Peng  
December 27, 2026 · Version 1.1.0  
[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Arithmetic certificate](verify.py) · [Lean 4 companion](kallin-four-eight-balls-lean4-l115.tar.xz)  
[Citation](CITATION.cff) · [Checksums](SHA256SUMS.txt) · [MIT license](LICENSE)

[Zenodo DOI for all versions](https://doi.org/10.5281/zenodo.25669483) · [First release (1.0.0)](https://doi.org/10.5281/zenodo.25669484) · [Repository](https://github.com/zxcipo753/polynomial-hulls-four-eight-congruent-balls)

Version 1.1.0 adds a partial Lean 4 formalization. The theorems, proofs and arithmetic certificate are unchanged.

## Results

**Theorem A.** Every union of four pairwise disjoint congruent closed Euclidean balls in $\mathbb C^n$ is polynomially convex. The conclusion also holds for four pairwise disjoint closed balls of possibly unequal radii if

$$
|c_i-c_j|^2\ge 2(r_i^2+r_j^2)\quad(i\ne j).
$$

Strict inequalities allow a loop of polynomials of degree at most two. The boundary case uses a limiting moment argument and polynomial approximation on three balls.

**Theorem B.** Set $r_*^2=9999/20000$ and $\xi=e^{2\pi i/3}$. Take the eight centers $\pm(1,0)$ and $\pm(i/\sqrt3,\sqrt{2/3}\,\xi^j)$ for $j=0,1,2$. Append zeros in dimensions above two. For $r_*\le\rho<1/\sqrt2$, the closed balls of radius $\rho$ are pairwise disjoint. Their union $K_\rho$ satisfies

$$
\{(z,w)\in\mathbb C^2\times\mathbb C^{n-2}: |z|\le 31/50,\ |w|^2\le \rho^2-r_*^2\}\subseteq\widehat{K_\rho}.
$$

At $\rho=7071/10000$ the product has transverse radius $\sqrt{4041}/10000$ in higher dimensions. In dimension two the hull contains the closed ball of radius $31/50$, and the open concentric ball of radius $2929/10000$ misses the union. Its boundary meets the union.

**Corollary C.** In every dimension $n\ge2$, the least number of disjoint congruent closed balls with nontrivial polynomial hull satisfies $5\le N_{\mathrm{eq}}(n)\le8$. The corresponding minimum with arbitrary radii satisfies $4\le N(n)\le N_{\mathrm{eq}}(n)$. The arguments leave the exact minima and the unrestricted four-ball question undecided.

## Relation to the earlier paper

Peiwei Wu and Qian Peng, [*Disjoint Euclidean balls whose polynomial hull gains interior*](https://doi.org/10.5281/zenodo.25665317), Zenodo.

The earlier Theorem 1 disproved the finite-family conjecture in every complex dimension at least two. Its Theorems 9 and 10 also give unit balls with arbitrarily large prescribed separation, allowing the number of balls to vary. The present paper addresses small fixed counts. Both proofs are independent of the earlier construction. The product inclusion uses the elementary slicing argument of its Proposition 7.

Section 3 explains the implication of Gorai's rotated-Lagrangian assertion for four balls. The cyclic products there obstruct the recentering used in the [2019 preprint](https://arxiv.org/pdf/1909.04094#page=5). They leave the assertion itself undecided.

## What Lean proves

**Four balls.** Lean verifies matrix compression, the elimination of the radii from the quadratic cost, the simultaneous reduction to a zero triangle and the pointwise inequalities in the normalized variables of Sections 6 and 7. The construction of the paths, the limiting moment argument and the winding argument remain in the paper.

**Equality on the cotangent segment (audit P1).** The conclusion of `Cotangent.path_nonnegative` is **nonnegativity** on the entire constrained segment. Strict positivity fails at an endpoint. In the notation of Section 7, take $(x_1,x_2,x_3)=(1,3/2,5)$, $(L,M,N)=(4,3,2)$ and $a=1$. Then $b=1/2$ and $c=1$. At $(q_1,q_2,q_3)=(1/2,0,1/2)$ we have $m=ac=1$, so the factor $1-ac$ in the second face formula vanishes. The value is zero for every $\kappa$. The function `boundary_cases` in [verify.py](verify.py) checks this equality.

The archived summary in `verification.json` and its generator `audit_export.py` use “positivity” for this conclusion. The correct term is “nonnegativity”. The Lean statement, `SCOPE.md` and the manuscript agree.

**Eight balls.** Lean proves disjointness and verifies the chart and vertex bounds in Finite tests 9.1 and 10.1. The slicing theorem `Eight.product_hull` assumes the inclusion of the closed ball of radius $31/50$ in the two-dimensional hull at $r_*$. For Finite test 13.1, `Finite.worked_prism` verifies the six scores and the surplus of 3,356 for one prism. The full boundary search runs in Python. The paper supplies the analytic arguments, including the two-dimensional inclusion.

The companion gives no complete Lean proof of Theorem A, Theorem B or Corollary C. It contains 124 named theorems across 20 modules. The archived `nanoda_bin` log records 20,801 checked declarations, including dependencies and generated declarations. See `LEAN_BUNDLE/SCOPE.md` for the hypotheses and `LEAN_BUNDLE/logs/statements.log` for the exported statements.

## Reproduction

### Package and Lean archive

Check [SHA256SUMS.txt](SHA256SUMS.txt) in a fresh copy of the package before rebuilding the PDF. The archive contains the audited project and its original reference files from version 1.0.0. The manuscript for version 1.1.0 is at the top level.

```sh
shasum -a 256 -c SHA256SUMS.txt
tar -xJf kallin-four-eight-balls-lean4-l115.tar.xz
(
  cd LEAN_BUNDLE &&
  python3 -B check_bundle.py &&
  python3 -B extract.py &&
  python3 -B trace_data.py
)
```

These Python checks verify the file inventory, hashes, recorded results, coefficient arrays and recurrence checkpoints. They use only the standard library. Replaying the proofs requires the separate toolchain described in `LEAN_BUNDLE/README.md`.

### Manuscript and arithmetic certificate

Use Tectonic for the paper and Python with NumPy and assertions enabled for the checks. The reference runs used Python 3.8.10 with NumPy 1.24.4 and Python 3.13.5 with NumPy 2.4.6. No optimizer, external data files or network access are needed for verification.

```sh
tectonic main.tex
OMP_NUM_THREADS=1 python3 verify.py
OMP_NUM_THREADS=1 python3 verify.py --bigint
```

The last command is optional. It replaces signed 64-bit geometric arrays with Python integers. Both modes use the same inequalities and the same 20 arrays of 2,640 integer coefficients. Floating point proposes supporting ellipsoids and interior parameters. Acceptance uses integer and rational comparisons. The two modes share the selection routines and the mathematical tests. Floating-point choices may affect the counts and minima on other platforms. A failed assertion terminates the run. A successful run ends with `PASS. Both parts complete. Q = 100000000.`

## What the arithmetic certificate checks

**Part I, Sections 2–7.** The proof is analytic. The program compares two expressions for the four-label inequality on rational inputs, including 72 grouped examples, 116 instances on the two grouped paths and 288 interpolation tests on the last path. Additional checks cover the collision $b=c$, the endpoint $ac=1$ and the four cyclic products in Section 3. The checks also test the distance coefficients and all eight sign patterns up to simultaneous reversal. The universal inequalities, passage to a weak limit and winding argument are analytic.

**Part II, Sections 8–13.** The integer arrays in `COEFFICIENTS` specify the discs of equation (10.1). At squared radius $9999/20000$ the program checks the scalar bounds and the symmetry matrices used for the disc computations, visits 96,361 sphere boxes with 10,300 leaves referred to discs, and verifies the three groups of transverse inverse bounds. The reference runs gave the following boundary comparisons. Each surplus is a lower bound for the scaled quadratic score after all error charges, in units of $10^{-8}$.

| Family | Parameter prisms | Minimum surplus |
| --- | ---: | ---: |
| Mesh | 93,912 | 3,356 |
| Direct primary | 22,080 | 9,168 |
| First auxiliary | 649 | 7,318 |
| Second auxiliary | 231 | 38,629 |
| Third auxiliary | 96 | 77,799 |

The last three rows count primary prisms. Each is checked against 2,516 auxiliary intervals and three rotations of the translations. The function `worked_prism` reproduces the six scores in Section 13. The harmonic graph, the passage from corners to whole boundaries, the fixed point argument, the maximum principles and the extension to the product by slicing are analytic parts of the proof.
