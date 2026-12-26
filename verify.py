"""Companion to Polynomial hulls of four and eight congruent balls.

Part I: exact rational examples for the phase calculations.
Part II: a finite certificate using the integer coefficient arrays below.
Run with assertions enabled. With --bigint, use Python integers for array
arithmetic too. Floating point proposes supports and interior parameters.
Only integer and rational inequalities certify the geometric inclusions.
"""

import math
import os
import sys
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import prod

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np  # Thread settings must precede NumPy.

if not __debug__:
    raise RuntimeError("Re-run without -O")

# Part I. Four balls

pairs = list(combinations(range(4), 2))


def complementary(i, j):
    k, l = sorted(set(range(4)) - {i, j})
    return (k, l) if (i + j) % 2 else (l, k)


def norm(v):
    return v[0] ** 2 + v[1] ** 2


def dot2(a, b):
    return a[0] * b[0] + a[1] * b[1]


def sine(a, b):
    return a[1] * b[0] - a[0] * b[1]


def pairform(h, i, j):
    return h[min(i, j), max(i, j)]


def omega(o, i, j):
    return (o[i, j] if i < j else -o[j, i]) if i != j else 0


def area(o, i, j, k):
    return omega(o, i, j) + omega(o, j, k) + omega(o, k, i)


def sign(t):
    return int(t > 0) - int(t < 0)


def check_expression(v, w, h, o):
    """Vectors v are unnormalized (cos, sin) pairs, w_i = p_i / |v_i|^2.
    Return the constant term, coefficient after removing sqrt(prod(w)),
    and radicand. Compare the signed square-root terms by sign and square.
    """
    p = [norm(x) * s for x, s in zip(v, w)]
    assert all(a >= 0 for a in p) and sum(p) == 1
    assert sum(a[0] * a[1] * s for a, s in zip(v, w)) == 0
    assert sum(a[0] ** 2 * s for a, s in zip(v, w)) == F(1, 2)
    const = coef = F(0)
    base = extra = F(0)
    for i, j in pairs:
        k, l = complementary(i, j)
        u, other = sine(v[i], v[j]), sine(v[k], v[l])
        term = h[i, j] * u + 2 * o[i, j] * dot2(v[i], v[j])
        const += w[i] * w[j] * u * term
        coef += other * term
        base += w[i] * w[j] * u * u
        extra += other * u
    assert base == F(1, 4) and extra == 0
    # Row sums of -Re H off the diagonal and the like-sign bound in Section 5.
    rows = [F(0)] * 4
    skew = [F(0)] * 4
    for i, j in pairs:
        k, l = complementary(i, j)
        a = sine(v[i], v[j])
        for label in (i, j):
            rows[label] += w[i] * w[j] * a**2
            skew[label] += a * sine(v[k], v[l])
    assert rows == [a / 2 for a in p] and not any(skew)
    for mask in range(8):
        direct = cross = F(0)
        for i, j in pairs:
            if (mask >> i ^ mask >> j) & 1:
                continue
            k, l = complementary(i, j)
            a = sine(v[i], v[j])
            direct += w[i] * w[j] * a**2
            cross += a * sine(v[k], v[l])
        assert direct >= 0 and direct**2 >= prod(w) * cross**2
    return const, coef, prod(w)


def grouping(T, z, s, h, o):
    """Recompute the two diagonals and the off-diagonal of the grouped form."""
    assert 0 < z < 1 and T > 0
    b = T * z
    a = (T / z - b) / (1 + T * T)
    v = [(F(1), F(0)), (-a, F(1)), (b, F(1)), (b, F(1))]
    w0 = a / (2 * (a + b))
    w1 = b / (2 * (a + b))
    w = [(1 - a * b) / 2, w1, s * w0, (1 - s) * w0]
    const, coef, r = check_expression(v, w, h, o)
    g = (1 + T * T) * z * z / (1 - z * z)
    diag = [
        h[0, j] + T * T * h[1, j] + g * h[0, 1] + 2 * T * z * area(o, 0, 1, j)
        for j in (2, 3)
    ]
    off = T * (h[0, 2] - h[0, 3] - h[1, 2] + h[1, 3]) / 2 - z * (
        area(o, 1, 2, 3) + T * T * area(o, 0, 2, 3)
    )
    normal = w[0] * w0
    assert const == normal * (s * diag[0] + (1 - s) * diag[1])
    assert r * coef**2 == 4 * s * (1 - s) * (normal * off) ** 2
    if r:
        assert sign(coef) == sign(off)
    return diag[0], diag[1], off


def triangle_data(x, lam, W):
    assert sum(lam) == 1
    h = {(i, j): (2 * W * x[i] if j == 3 else F(0)) for i, j in pairs}
    o = {(i, j): F(0) for i, j in pairs}
    o[1, 2] = W
    o[1, 3] = lam[2] * W
    o[2, 3] = -lam[1] * W
    return h, o


def relabel(h, o, order):
    return (
        {(i, j): pairform(h, order[i], order[j]) for i, j in pairs},
        {(i, j): omega(o, order[i], order[j]) for i, j in pairs},
    )


def tests_group():
    total = direct = 0
    W = F(17, 9)
    for T in map(F, [F(1, 63), F(1, 3), F(7, 11), 1, 2, 37]):
        for s in map(F, [0, F(1, 5), F(1, 2), 1]):
            h = {(i, j): F((4 * i - j) ** 2 - 6, i + j + 1) for i, j in pairs}
            o = {(i, j): F(i * j - 3, 2 * i + j) for i, j in pairs}
            for z in (F(1, 71), F(1, 2), F(39, 40)):
                grouping(T, z, s, h, o)
                direct += 1
            for a, b, L, M in (
                (1, 3, F(1, 3), F(1, 2)),
                (5, 2, F(5, 3), F(-2, 3)),
                (1, 4, -F(1, 3), F(4, 3)),
                (F(1, 100), 10, 1, 0),
            ):
                lam = list(map(F, [L, M, 1 - L - M]))
                a, b = F(a), F(b)
                x = [a, b, F(2)]
                d0 = b - a
                m1 = a + d0 * L
                m2 = b - d0 * M
                assert m1 >= 0 and m2 >= 0
                G = a / T + b * T
                K = L / T - M * T
                J = 2 * G + d0 * K
                assert J == (a + m1) / T + (b + m2) * T
                assert J * J - d0 * d0 * (K * K - 4 * lam[2]) == 4 * (
                    a * m1 * (1 + T**-2) + b * m2 * (1 + T**2)
                )
                z = d0 * d0 / J
                if z >= 1:
                    continue
                h, o = triangle_data(x, lam, W)
                f, g, r = grouping(T, z, s, h, o)
                assert f == 2 * W * T * z and g == 2 * W * T * (G + z * lam[2])
                assert r == W * T * (d0 - z * K) and f * g >= r * r
                total += 1
            for L, M in ((F(-11, 5), F(-2, 3)), (F(0), F(-3)), (F(0), F(0))):
                lam = [1 - L - M, L, M]
                x = [F(5), F(3), F(2, 7)]
                z = T * (x[1] - x[2]) / (1 + lam[0] * T * T)
                if z >= 1:
                    continue
                h, o = relabel(*triangle_data(x, lam, W), (3, 0, 1, 2))
                f, g, r = grouping(T, z, s, h, o)
                assert r == 0 and f > 0 and g > 0
                total += 1
    print("general grouped formulas:", direct, "two grouped paths:", total)


def tests_remaining():
    n = 0
    endpoints = set()
    W = F(13, 7)
    for M, N in ((F(1, 9), F(11, 10)), (F(5), F(3, 2)), (F(3, 5), F(9)), (F(2), F(2))):
        L = M + N - 1
        for x in (
            [F(2, 5), F(3, 5), F(7, 5)],
            [F(1, 99), F(1, 5), F(100)],
            [F(1), F(2), F(3)],
        ):
            A = x[1] - x[0]
            B = x[2] - x[0]
            C = x[2] - x[1]
            h, o = triangle_data(x, [-L, M, N], W)
            for a in (F(1, 77), F(1, 5), F(3, 4), F(1), F(8), F(201)):
                b = 1 / (N * a)
                c = (B * b + C * a) / (A + L * b + M * a)
                assert M * c < B and a * b < 1
                assert (
                    1 + B * b + C * a - A * c - L * b * c - M * a * c - N * a * b == 0
                )
                v = [(-a, F(1)), (b, F(1)), (c, F(1)), (F(1), F(0))]
                q0 = [b / (a + b), a / (a + b), F(0)]
                e0 = (1 - a * b) * (x[0] * b + x[1] * a + N * a * b) / (a + b)
                if a * c <= 1:
                    q1 = [c / (a + c), F(0), a / (a + c)]
                    e1 = (1 - a * c) * (x[0] * c + x[2] * a - M * a * c) / (a + c)
                    endpoints.add("q2=0")
                else:
                    assert c > b
                    q1 = [
                        (1 + b * c) / ((a + b) * (a + c)),
                        (a * c - 1) / ((a + b) * (c - b)),
                        (1 - a * b) / ((a + c) * (c - b)),
                    ]
                    e1 = prod(q1) * (a + b) * (a + c) * (c - b)
                    endpoints.add("m=1")
                assert e0 >= 0 and e1 >= 0
                for r in (F(0), F(1, 4), F(3, 5), F(1)):
                    q = [(1 - r) * u + r * v for u, v in zip(q0, q1)]
                    m = q[0] * a * a + q[1] * b * b + q[2] * c * c
                    weights = [f / 2 for f in q] + [(1 - m) / 2]
                    const, coeff, _ = check_expression(v, weights, h, o)
                    assert coeff == 0 and 2 * const == W * ((1 - r) * e0 + r * e1)
                    n += 1
    assert endpoints == {"q2=0", "m=1"}
    print(
        "ungrouped formula, kappa cancellation, endpoints and affine interpolation:", n
    )


def boundary_cases():
    """The coincident cotangents and the endpoint ac = 1 are both allowed."""
    a, b = F(1), F(1, 2)
    L, M, N = F(4), F(3), F(2)
    for last, expected in [(F(19, 6), b), (F(5), a)]:
        x = [F(1), F(3, 2), last]
        A, B, C = x[1] - x[0], x[2] - x[0], x[2] - x[1]
        c = (B * b + C * a) / (A + L * b + M * a)
        assert c == expected
        h, o = triangle_data(x, [-L, M, N], F(1))
        v = [(-a, F(1)), (b, F(1)), (c, F(1)), (F(1), F(0))]
        for t in (F(0), F(1, 2), F(1)):
            q2, q3 = (1 - t) * a / (a + b), t * a / (a + c)
            q1 = 1 - q2 - q3
            m = a * a * q1 + b * b * q2 + c * c * q3
            if c == b:
                assert m == 1 / N
            value, skew, _ = check_expression(
                v, [q1 / 2, q2 / 2, q3 / 2, (1 - m) / 2], h, o
            )
            assert skew == 0 and value >= 0
            assert (value == 0) == (a * c == 1 and t == 1)
    print("Boundary checks passed for b = c and ac = 1.")


def cone_example():
    """Cyclic Hermitian products using pairs of integers for Gaussian integers."""

    def multiply(u, v):
        x, y = u
        a, b = v
        return x * a - y * b, x * b + y * a

    def inner(u, v):
        terms = [multiply((x, -y), z) for (x, y), z in zip(u, v)]
        return tuple(map(sum, zip(*terms)))

    pts = [((1, 0), (0, 0)), ((0, 0), (1, 0)), ((0, 2), (0, 0)), ((0, 0), (0, 3))]
    products = []
    for base in pts:
        vectors = [
            [(x - a, y - b) for (x, y), (a, b) in zip(pt, base)]
            for pt in pts
            if pt != base
        ]
        t = (1, 0)
        for u, v in zip(vectors, vectors[1:] + vectors[:1]):
            t = multiply(t, inner(u, v))
        products.append(t)
    assert products == [(5, -15), (10, 20), (80, 60), (810, -180)]
    print("All four cyclic products in the cone example are nonreal.")


def four_balls():
    print("Part I. Algebraic examples for the four-ball proof")
    tests_group()
    tests_remaining()
    boundary_cases()
    cone_example()


# Part II. Eight balls

Q = 10**8
P = 10**9
H = 10**24
INT = object if "--bigint" in sys.argv[1:] else np.int64
R = F(31, 50)
RADIUS_SQ = F(9999, 20000)
s = (R * R + 1 - RADIUS_SQ) / (2 * R)
bt = F(700893307982990, 10**15)
lam = F(77161198133318, 10**15)
C = np.array([71326613, 70089331, 0, 0], dtype=INT)
M = np.array(
    [
        [62000000, 0, 0, 0],
        [0, 35795717, 35795717, 35795717],
        [0, 50622788, -25311394, -25311394],
        [0, 0, 43840620, -43840620],
    ],
    dtype=INT,
)
# J multiplied by sqrt(3).
J = np.array([[0, -1, -1, -1], [1, 0, -1, 1], [1, 1, 0, -1], [1, -1, 1, 0]], dtype=INT)


def constants():
    """Check the rational brackets used for the support table and sphere test."""
    assert RADIUS_SQ < F(1, 2) and (1 - RADIUS_SQ) * Q == 50005000 and R * R * Q == 38440000
    lo = bt - F(1, 10**15)
    hi = bt + F(1, 10**15)
    assert lo * lo < 1 - s * s < hi * hi

    assert F(70089, 100000) < lo < hi < F(70090, 100000)

    def series(x, sign=-1):
        assert 0 < x <= F(1, 5)
        return sum(x ** (2 * j + 1) * sign**j / (2 * j + 1) for j in range(20))

    pi = 16 * series(F(1, 5)) - 4 * series(F(1, 239))
    d = pi / 2 + series((1 - RADIUS_SQ - R * R) / (2 * R * bt))
    log = series((RADIUS_SQ - R * R) / (RADIUS_SQ + R * R), 1)
    assert F(17, 10) < d < F(171, 100)
    assert abs(log / d - lam) < F(1, 10**15) and d > F(6975, 4096) + F(1, 10**6)
    assert F(71326, 100000) < s < F(71327, 100000)
    assert (s + (lam - F(1, 10**14)) * lo) / 2 > F(38367, 100000)
    assert abs(int(C[0]) - s * Q) < 1 and abs(int(C[1]) - bt * Q) < F(99, 100)
    for k, v in [(3, 35795717), (6, 25311394), (2, 43840620)]:
        assert (v - 1) ** 2 * k < (R * Q) ** 2 < (v + 1) ** 2 * k
    assert np.array_equal(J.T @ J, 3 * np.eye(4, dtype=INT))
    U = np.eye(4, dtype=INT)[:, [2, 0, 3, 1]] * [1, 1, -1, 1]
    assert np.array_equal(U @ J, -J @ U)
    for order, sign, op in [
        ([0, 2, 3, 1], [1, 1, 1, 1], 1),
        ([0, 2, 1, 3], [1, -1, -1, -1], -1),
    ]:
        A = np.eye(4, dtype=INT)[:, order] * sign
        assert np.array_equal(A @ J, op * J @ A)


def supports():
    # q = exp((lambda + i)/4096), evaluated by its power series.
    x, y = H, 0
    a, b = H, 0
    h = int(lam * H)
    for i in range(1, 9):
        a, b = (a * h - b * H) // (H * 4096 * i), (b * h + a * H) // (H * 4096 * i)
        x += a
        y += b
    c = int(H * (1 - RADIUS_SQ - R * R) / (2 * R * bt))
    k = int(H * R / bt)
    a, b = H, 0
    table = []
    for i in range(6976):
        table.append(((a * H + c * b) * Q // H**2, k * b * Q // H**2))
        a, b = (a * x - b * y) // H, (a * y + b * x) // H
    table.append((0, Q))
    assert all(
        0 <= a <= 11 * Q // 10 and 0 <= b <= 11 * Q // 10 and a + b <= 17 * Q // 10
        for a, b in table
    )
    return np.array(table, dtype=INT)


TABLE = supports()


@lru_cache(None)
def nodes(den):
    assert 1000 <= den <= 100000
    m = (1048 * den + 999) // 1000
    a, b = H, 0
    u, v, D = den * den - 1, 2 * den, den * den + 1
    pts = []
    for _ in range(m + 1):
        pts.append((a * P // H, b * P // H))
        a, b = (a * u - b * v) // D, (a * v + b * u) // D
    return np.array(pts, dtype=INT)


def unpack(u):
    assert len(u) % 4 == 1 and 1 <= len(u) <= 141
    assert u[0] > 0
    assert all(type(c) is int for c in u)
    assert sum(map(abs, u)) <= 3 * Q
    yield 1, 2, u[0], 0
    for i in range(1, len(u), 4):
        k = (1 + (i - 1) // 4) * 3
        yield k, 0, u[i], u[i + 1]
        yield k + 1, 2, u[i + 2], u[i + 3]


def normup(x, y):
    return math.isqrt(int(x) ** 2 + int(y) ** 2) + 1


def curvature(u):
    return sum(k * k * normup(x, y) for k, j, x, y in unpack(u))


def ceiling(a, b):
    return -(-int(a) // int(b))


def sag(u, den):
    return ceiling(31 * curvature(u), 100 * den * den)


def evaluate(u, pts):
    # Powers are kept in units 1/P, final coordinates in units 1/Q.
    A, B = pts.T
    x = np.full(len(pts), P, dtype=INT)
    y = np.zeros_like(x)
    v = np.zeros((len(x), 4), dtype=INT)
    m = 0
    for k, j, a, b in unpack(u):
        while m < k:
            x, y = (x * A - y * B) // P, (x * B + y * A) // P
            m += 1
        v[:, j] += a * x - b * y
        v[:, j + 1] += a * y + b * x
    return v // P + C


def actual(v):
    assert np.max(np.abs(v)) < 4 * Q
    return v @ M // Q


def guide(V):
    # Untrusted floating point hints for selecting the ellipsoid.
    u = V.astype(float) / Q
    X = np.abs(u)
    Y = u @ J.astype(float) / math.sqrt(3)
    A = 0.3844 - X * X - Y * Y
    B = A + 2 * X - 0.88445
    T = float(R / bt) * B + float((1 - RADIUS_SQ - R**2) / (2 * R * bt)) * A
    phi = np.arctan2(T, A) + math.atan(float(lam))
    ix = np.where(
        (phi < 0) | (phi > 1.70308667),
        np.where(A >= B, 0, 6976),
        np.clip(np.rint(phi * 4096), 0, 6975),
    ).astype(int)
    assert np.all((ix >= 0) & (ix < len(TABLE)))
    vals = TABLE[ix].astype(float) / Q
    scores = vals[:, :, 0] * A + vals[:, :, 1] * B + X * X + Y * Y
    j = scores.argmax(axis=1)
    i = np.arange(len(u))
    return j, np.where(u[i, j] >= 0, 1, -1).astype(INT), *TABLE[ix[i, j]].T


def scores(v, hints):
    assert v.dtype == INT and np.max(np.abs(v)) <= 150000000
    j, sign, a, b = hints
    x = sign * v[..., np.arange(len(j)), j]
    y = np.sum(v * J.T[j], axis=-1)
    z = (3 * x * x + y * y) // (3 * Q)
    t = np.sum(v * v, axis=-1) // Q
    return (a * 38440000 + b * (2 * x - 50005000) - (a + b - Q) * z) // Q - t


def arcs(V):
    # V has shape (number of vertices, number of nodes, 4)
    hints = guide(np.mean(V[:, :-1] + V[:, 1:], axis=0) * 0.5)
    return np.minimum.reduce(
        [scores(v, hints) for row in V for v in (row[:-1], row[1:])]
    )


def worked_prism(V, sags):
    """Reproduce the six scores in Section 13 using the specified support."""
    vertices = (0, 1, 3)
    points = np.array([V[j][3881:3883] for j in vertices])
    expected = [[28378, 27757], [5268, 4884], [67283, 68377]]
    a, b = TABLE[5370]
    hints = (np.array([2, 2]), np.ones(2, dtype=INT), a, b)
    values = scores(points, hints)
    assert values.tolist() == expected
    charge = max(sags[j] for j in vertices)
    assert charge == 276 and int(values.min()) - 100 - 3 * (200 + charge) == 3356


def base(data, den=6400):
    """A common ellipsoid contains the six corners of each mesh prism."""
    X = [140000, 400000, 800000, 1600000, 3300000, 6400000, 9500000, 13000000]
    assert len(data) == len(X) and all(len(row) == 2 for row in data)
    V = []
    sags = []
    for x, row in zip(X, data):
        for y, u in zip([-103 * x // 100, min(195 * x // 100, 3120000)], row):
            t = evaluate(u, nodes(den))
            t[:, :2] -= [x, y]
            V.append(actual(t))
            sags.append(sag(u, den))
    if den == 6400:
        worked_prism(V, sags)
    lows = []
    for i in range(0, len(V) - 2, 2):
        tri = ((0, 2, 3), (0, 1, 3)) if i < 8 else ((1, 2, 3), (0, 1, 2))
        for tr in tri:
            jj = [i + j for j in tr]
            g = arcs(np.array([V[j] for j in jj]))
            budget = 100 + 3 * (200 + max(sags[j] for j in jj))
            assert budget < Q // 100
            lows.append(int(g.min()) - budget)
    assert min(lows) > 0
    print(f"Mesh: 14 triangles, {len(g)} arcs each, minimum surplus {min(lows)}/Q.")


def parameters(V, u):
    # Only suggestions. A signed permutation brings the point to the chart.
    W = V.astype(float) / Q
    w = (2 * W[:, 1] - W[:, 2] - W[:, 3]) / math.sqrt(6) + 1j * (
        W[:, 2] - W[:, 3]
    ) / math.sqrt(2)
    w /= 0.62
    a = [(x + 1j * y) / Q for k, j, x, y in unpack(u) if j == 2]
    r = w / a[0]
    for _ in range(26):
        r = w / np.polynomial.polynomial.polyval(r**3, a)
    assert np.max(np.abs(r)) < 0.99
    return np.rint(P * np.stack([r.real, r.imag], axis=1)).astype(np.int64).astype(INT)


def subarcs(V, hints, offset):
    vals = V[None, :, :] + offset[:, None, :]
    return np.min(scores(vals, hints), axis=1)


def auxscores(V, aux, nominal, den):
    # One translation for each endpoint of each primary parameter prism.
    pts = parameters(V, aux)
    assert np.all((-P <= pts) & (pts <= P))
    assert np.all(np.sum(pts * pts, axis=1) < P * P)
    off = V - actual(evaluate(aux, pts))
    T = evaluate(aux, nodes(den))
    T0 = T.copy()
    T0[:, :2] -= nominal
    W = actual(T0)
    hints = guide((W[1:] + W[:-1]) * 0.5)
    W = actual(T)
    vals = []
    for k in range(0, len(off), 12):
        z = off[k : k + 12]
        # The translation may have transverse components. Test its whole orbit.
        tests = []
        for _ in range(3):
            tests.extend([subarcs(W[:-1], hints, z), subarcs(W[1:], hints, z)])
            z = z[:, [0, 2, 3, 1]]
        vals.append(np.minimum.reduce(tests))
    return pts, np.concatenate(vals)


def err_aux(u, pts):
    # Upper bound using the variance of the six complex interpolation nodes.
    r2 = np.max(np.sum(pts * pts, axis=2), axis=1)
    dia2 = np.zeros(len(pts), dtype=INT)
    for i in range(6):
        for j in range(i):
            diff = pts[:, i] - pts[:, j]
            dia2 = np.maximum(dia2, np.sum(diff * diff, axis=1))
    errs = []
    bounds = {}
    for r, sq in zip(r2, dia2):
        v = ceiling(math.isqrt(int(r)) + 1, P // 100)
        assert 1 <= v <= 100
        if v not in bounds:
            bound = sum(
                F(v, 100) ** (k - 2) * normup(x, y) * k * (k - 1)
                for k, j, x, y in unpack(u)
                if k >= 2
            )
            bounds[v] = math.ceil(bound)
        # Half the variance is at most (5/24) times the squared diameter.
        errs.append(ceiling(31 * bounds[v] * int(sq), 240 * P**2))
    assert max(errs) < 10**12
    return np.array(errs, dtype=INT)


def primary(u, aux, den=22000, subden=2400):
    """Each primary prism is direct or uses one translated auxiliary disc."""
    cn = [(0, 0), (200000, -206000), (200000, 240000)]
    v = evaluate(u, nodes(den))
    V = np.array([actual(v - [x, y, 0, 0]) for x, y in cn])
    g = arcs(V)
    budget = 100 + 3 * (200 + sag(u, den))
    # Use auxiliary discs even for small positive direct surpluses.
    cutoff = budget + 9000
    ids = np.where(g <= cutoff)[0]
    print(f"Primary: {len(g)} arcs, {len(ids)} assigned to auxiliary discs.")
    assert budget < Q // 100 and len(aux) == 3
    assert np.any(g > cutoff)
    print(f"Direct primary minimum surplus {int(g[g > cutoff].min()) - budget}/Q.")
    remain = set(map(int, ids))
    for a, nom, cut in [
        (0, [1100000, 1500000], 655),
        (1, [700000, 600000], 667),
        (2, [500000, 150000], 1200),
    ]:
        seg = np.array(
            [i for i in sorted(remain) if 1200 * i <= cut * len(g)], dtype=np.int64
        )
        if not len(seg):
            continue
        idx, pos = np.unique(np.r_[seg, seg + 1], return_inverse=True)
        targets = V[:, idx, :][:, :, [2, 0, 3, 1]] * [1, 1, -1, 1]
        pts, low = auxscores(targets.reshape(-1, 4), aux[a], nom, subden)
        # The six rows are the two endpoints for each of three vertices.
        assert np.array_equal(idx[pos], np.r_[seg, seg + 1])
        pts = (
            pts.reshape(3, len(idx), 2)[:, pos, :].reshape(6, -1, 2).transpose(1, 0, 2)
        )
        low = low.reshape(3, len(idx))[:, pos].reshape(6, -1).min(axis=0)
        err = err_aux(aux[a], pts)
        need = 100 + 3 * (600 + sag(u, den) + sag(aux[a], subden) + err)
        surplus = int((low - need).min())
        assert np.max(need) < Q // 100 and surplus > 0, (a, surplus)
        print(f"Auxiliary {a + 1}: {len(seg)} prisms, minimum surplus {surplus}/Q.")
        remain.difference_update(map(int, seg))
    assert not remain


def inverse_bounds(data):
    """Bounds for the transverse inverse on the circle of radius 9/25."""
    rho = F(9, 25)

    def bounds(u):
        lower = F(u[0], Q)
        upper = F(0)
        for k, j, x, y in unpack(u):
            value = F(normup(x, y), Q)
            if j == 0:
                upper += value * rho ** (k - 3)
            elif k > 1:
                lower -= value * rho ** (k - 1)
        return lower, upper

    def group(items, eta):
        b = [bounds(u) for u in items]
        ell = min(p[0] for p in b)
        m = max(p[1] for p in b)
        assert rho * ell > F(22, 100) and m < eta * ell**3

    group([data["primary"]], F(4, 5))
    group([u for row in data["mesh"][:4] for u in row], F(4, 5))
    group([u for row in data["mesh"] for u in row], F(6, 5))
    print("Inverse bounds passed for all three groups.")


def sphere(depth=16):
    """Integer octree on the chart (C,a,b,c) divided by its Euclidean norm."""
    C = 1 << depth
    stack = [(0, 0, 0, C)]
    total = local = 0
    while stack:
        a, b, c, h = stack.pop()
        total += 1
        amin, m, n = [max(abs(x) - h, 0) for x in (a, b, c)]
        u, v, w = [abs(x) + h for x in (a, b, c)]
        lower = C * C + amin * amin + m * m + n * n
        upper = C * C + u * u + v * v + w * w
        spread = sum((abs(q) + 2 * h) ** 2 for q in (a - b, b - c, c - a))
        if 25 * C * C >= 9 * upper and 10000 * spread <= 3 * 22**2 * lower:
            local += 1
            continue
        ranges = [
            (C, C, abs(a + b + c) + 3 * h),
            (amin, u, abs(-C + b - c) + 2 * h),
            (m, v, abs(-C - a + c) + 2 * h),
            (n, w, abs(-C + a - b) + 2 * h),
        ]
        if any(
            9 * 10**10 * X**2 * lower
            > (3 * 32960 * upper + 38367 * (3 * Y * Y + Z * Z)) ** 2
            for X, Y, Z in ranges
        ):
            continue
        assert h > 1, (a, b, c)
        d = h // 2
        for x in (a - d, a + d):
            for y in (b - d, b + d):
                for z in (c - d, c + d):
                    stack.append((x, y, z, d))
    split, rem = divmod(total - 1, 8)
    assert rem == 0 and (total, split, local) == (96361, 12045, 10300)
    assert total - split - local == 74016
    print(f"Sphere: {total} boxes visited, {local} leaves referred to discs.")


def eight_balls():
    print("Part II. Eight-ball certificate")
    constants()
    data = COEFFICIENTS
    assert len(data["primary"]) == 141
    assert all(len(u) == 141 for row in data["mesh"] for u in row)
    assert all(len(u) == 81 for u in data["auxiliary"])
    radius = F(7071, 10000)
    assert (1 - radius) == F(2929, 10000)
    assert (1 - R) ** 2 < RADIUS_SQ < radius**2 < F(1, 2)
    assert 2 - 4 * RADIUS_SQ == F(1, 5000)
    assert radius**2 - RADIUS_SQ == F(4041, Q)
    sphere()
    inverse_bounds(data)
    base(data["mesh"])
    primary(data["primary"], data["auxiliary"])
    print("PASS. Both parts complete. Q = 100000000.")


# Coefficients are exact integers in units 1/Q. Each array starts with the
# linear transverse coefficient. Each subsequent quadruple gives real and
# imaginary parts for the axial and transverse monomials of one order.
# fmt: off
COEFFICIENTS = {
    "primary": [
        70328502,
        23607779, -7460626, -6702275, 1520338, -10262382, 4712901, 2111840, -892030,
        5860960, -3398836, -942406, 749950, -3794672, 2812734, 429783, -685745,
        2573772, -2509922, -121955, 618549, -1728408, 2309959, -91488, -529323,
        1082531, -2132753, 242541, 417158, -565269, 1942166, -341386, -288325,
        148118, -1724763, 392464, 152273, 179916, 1480152, -399818, -19422,
        -423540, -1215779, 368917, -100346, 586714, 943558, -307269, 198672,
        -674852, -677331, 223750, -269407, 696189, 430493, -128174, 309337,
        -661616, -214834, 30308, -318078, 584218, 39060, 60812, 298086,
        -478270, 91571, -137635, -254009, 358174, -175732, 194546, 192159,
        -237312, 215806, -228270, -119918, 127312, -217289, 237903, 44853,
        -37312, 188307, -224614, 25847, -26713, -138653, 191519, -85854,
        61984, 78858, -143322, 130203, -68849, -19530, 85676, -155396,
        50790, -29740, -24944, 159696, -13921, 60768, -32390, -142954,
        -33227, -67867, 79778, 107001, 80225, 47889, -110775, -55375,
        -115530, -1417, 119401, -6004, 127057, -66176, -100571, 67471,
        -103904, 142720, 52022, -112471, 40938, -205760, 18122, 111063,
        48555, 217451, -64154, -11059, -97126, -124832, -80598, -220861,
        -86941, -100950, -15690, -33641,
    ],
    "auxiliary": [
        [
            69903234,
            23310968, -7806069, -6580118, 407332, -10451784, 3565446, 1865353, -479600,
            5944940, -2187382, -669406, 433942, -3820826, 1554877, 212324, -345583,
            2642240, -1189367, -10894, 254907, -1922459, 952694, -79136, -182617,
            1448812, -796565, 121233, 132999, -1109573, 694559, -147178, -98773,
            842027, -622250, 169736, 67564, -615688, 556258, -187901, -29309,
            422519, -478501, 193430, -18751, -268200, 381716, -177896, 70511,
            162290, -271754, 138829, -113325, -108896, 165058, -83341, 133519,
            100241, -81713, 28228, -123625, -115285, 36435, 4475, 88499,
            123632, -27657, 4882, -50871, -96410, 30026, -56909, 51826,
            27615, 7521, 82236, -116281, 14902, -113530, 13762, -33991,
        ],
        [
            69800090,
            23428890, -7563540, -6617458, 352238, -10580429, 3485650, 1951890, -474714,
            6092945, -2216333, -754878, 483320, -3956535, 1674312, 262123, -433032,
            2729912, -1373113, -9084, 351207, -1940275, 1162120, -128152, -256958,
            1397021, -989329, 196795, 163957, -1009872, 836773, -221153, -80621,
            729322, -698822, 216409, 11399, -525232, 573463, -193279, 42179,
            378922, -460452, 158827, -79878, -277432, 360231, -118861, 102183,
            211196, -274708, 78808, -109717, -171377, 205339, -44592, 105182,
            148069, -152477, 22357, -94034, -130483, 111531, -17388, 86236,
            109240, -70788, 31046, -95348, -79092, 11578, -57025, 124829,
            41426, 78150, 71304, -91324, 8484, -115924, 11037, -39470,
        ],
        [
            69734038,
            23461171, -7429033, -6652930, 231448, -10677602, 3346036, 2015192, -432379,
            6215294, -2140938, -825493, 487744, -4087836, 1662457, 320744, -471754,
            2849666, -1416895, -42803, 409732, -2030613, 1245671, -123711, -318517,
            1448894, -1091408, 217047, 213389, -1025106, 936105, -254959, -108708,
            719256, -779239, 250508, 16688, -506468, 628109, -216603, 54025,
            367041, -492668, 166031, -98622, -281874, 380373, -111893, 117709,
            232798, -295801, 65071, -115831, -202481, 236965, -33795, 101997,
            176658, -196153, 22153, -88397, -145790, 159581, -29336, 89014,
            106916, -108172, 49026, -116448, -65189, 21735, -66611, 164958,
            33253, 101300, 46459, -118857, -15259, -137825, 6233, -49642,
        ],
    ],
    "mesh": [
        [  # x = 0.0014, lower and upper vertices
            [
                69816831,
                23475080, -7335419, -6725795, 325563, -10719589, 3460109, 2122869, -462304,
                6327032, -2296712, -952305, 521150, -4254568, 1857643, 453726, -528475,
                3052850, -1661261, -168701, 496149, -2250199, 1547316, -17621, -434094,
                1663285, -1453528, 142064, 352381, -1212289, 1355774, -219810, -261038,
                858716, -1247132, 259913, 169231, -581296, 1128763, -270134, -84375,
                366058, -1005325, 257959, 11628, -201927, 882197, -230627, 46239,
                79276, -763963, 194638, -88604, 10394, 653670, -155281, 116545,
                -74354, -552738, 116444, -132284, 118353, 461434, -80482, 138463,
                -146701, -379296, 48504, -137577, 162371, 305684, -20757, 131634,
                -167349, -240224, -3008, -122016, 163202, 182974, 23058, 109567,
                -151439, -134467, -39478, -94743, 133886, 95374, 52060, 77913,
                -112802, -66162, -60379, -59654, 90781, 46784, 64055, 40843,
                -70545, -36283, -62884, -22744, 54347, 32813, 57195, 6873,
                -43521, -33752, -48135, 5238, 38110, 36087, 37770, -12390,
                -36487, -37158, -29195, 14328, 35219, 35353, 26307, -12256,
                -29000, -31446, -33344, 9619, 11512, 29837, 51915, -12222,
                21076, -38383, -65775, 21208, -55537, 57556, -24814, 16503,
                2414, -3625, 3639, -3552,
            ],
            [
                69934648,
                23418449, -7448579, -6757297, 336457, -10703897, 3519959, 2128576, -472192,
                6314497, -2334573, -946764, 527630, -4238795, 1881603, 443260, -529899,
                3034378, -1673524, -157260, 491989, -2231539, 1548857, -27055, -424958,
                1647555, -1445674, 147341, 339794, -1202329, 1340801, -219740, -247195,
                856455, -1228090, 254441, 156530, -587473, 1109146, -260193, -74932,
                379994, -988584, 245275, 6969, -221691, 871116, -217391, 45478,
                102063, -760272, 183092, -82753, -12263, 657772, -147298, 106865,
                -54771, -563785, 113123, -120653, 104180, 477467, -82068, 126965,
                -139173, -397591, 54374, -128196, 161465, 323355, -29537, 125872,
                -171860, -254707, 6850, -120660, 170995, 192519, 14096, 112552,
                -159923, -138407, -33119, -101184, 140471, 94220, 49459, 86301,
                -115480, -61478, -61864, -68108, 88463, 40757, 69018, 47607,
                -63260, -31355, -69984, -26572, 43362, 31076, 64593, 7315,
                -31041, -36335, -53904, 7630, 26794, 42726, 40338, -16062,
                -28681, -45996, -27856, 16889, 32259, 43211, 21643, -11102,
                -30612, -34331, -27285, 2932, 15412, 24270, 47454, -935,
                18393, -23978, -65430, 13391, -55867, 42210, -21543, -1391,
                168, -12963, 3591, -6115,
            ],
        ],
        [  # x = 0.004, lower and upper vertices
            [
                69664261,
                23562554, -7283862, -6692707, 362575, -10740020, 3452146, 2110612, -493821,
                6333813, -2306461, -940400, 547639, -4253529, 1876134, 438721, -548235,
                3045148, -1682628, -151962, 508348, -2237270, 1567778, -33837, -439146,
                1647229, -1471134, 155632, 351716, -1195126, 1369956, -229364, -256729,
                841997, -1258346, 265157, 163480, -565875, 1138199, -271697, -79129,
                351878, -1014291, 257180, 8199, -188186, 891627, -229131, 47387,
                64785, -774045, 193868, -87905, 26777, 663802, -156115, 115090,
                -93277, -561692, 118959, -131396, 139720, 467666, -84034, 139260,
                -169514, -381403, 51919, -140652, 184916, 302857, -22659, 136862,
                -187599, -232540, -3751, -128570, 179214, 171563, 27076, 116040,
                -161910, -121274, -46642, -99512, 138495, 82828, 61428, 79540,
                -112388, -56680, -70341, -57253, 87236, 42146, 72653, 34438,
                -66408, -37180, -68345, -13412, 52237, 38544, 58504, -3374,
                -45430, -42234, -45453, 13898, 44559, 44249, 32720, -17160,
                -45955, -41752, -24713, 13940, 43944, 34291, 26150, -7523,
                -31842, -25138, -40425, 4307, 3972, 22472, 64750, -12952,
                38449, -38196, -71687, 32689, -69036, 69606, -53258, 23094,
                -14139, 6201, -2265, -1830,
            ],
            [
                69979649,
                23373512, -7598602, -6770841, 359290, -10680121, 3579075, 2117891, -498770,
                6285703, -2363351, -922404, 543597, -4203940, 1888152, 414845, -530745,
                2999393, -1658915, -133455, 478659, -2204532, 1515565, -40059, -402113,
                1635817, -1399577, 146651, 314252, -1210059, 1290186, -206097, -225878,
                883698, -1182204, 231671, 144894, -630151, 1076160, -234086, -75898,
                430967, -973779, 222126, 20358, -272479, 875985, -202435, 22645,
                144650, -782380, 179434, -55361, -40800, 691575, -155394, 80436,
                -42935, -602053, 130979, -100054, 108190, 512979, -105892, 115461,
                -155319, -424725, 79593, -126862, 184365, 338980, -51896, 133672,
                -195904, -258468, 23333, -134999, 191543, 186459, 4862, 130063,
                -174171, -125938, -30873, -118658, 147695, 79049, 52686, 101373,
                -116604, -46627, -68512, -79613, 85404, 27990, 77143, 55447,
                -58011, -20988, -78194, -31397, 37288, 22395, 72211, 10032,
                -24584, -28274, -60785, 6294, 19643, 34615, 46505, -15914,
                -20448, -37904, -32861, 18306, 23160, 35954, 24096, -14740,
                -22361, -29141, -24637, 9288, 12258, 21947, 36112, -9560,
                10204, -24005, -46133, 21460, -33517, 41915, -16677, 473,
                -3663, -11353, 1108, -5790,
            ],
        ],
        [  # x = 0.008, lower and upper vertices
            [
                69411242,
                23676007, -7193185, -6610259, 387536, -10737889, 3389589, 2057345, -513196,
                6298692, -2252461, -897247, 549533, -4210036, 1814575, 404529, -531561,
                3005938, -1605906, -132224, 477234, -2213666, 1476045, -34794, -402239,
                1647362, -1371684, 138409, 319129, -1221305, 1273905, -199441, -236491,
                890045, -1176376, 230766, 159358, -626910, 1077001, -241087, -90110,
                415443, -974981, 236333, 29525, -245513, 870232, -220418, 22215,
                110955, -763434, 196061, -64936, -7890, 656338, -165487, 98268,
                -66698, -551690, 130934, -121819, 116006, 452805, -94859, 135511,
                -143871, -362827, 59742, -139928, 154777, 284022, -27769, 136402,
                -153288, -217350, 389, -126835, 143440, 162524, 21849, 113253,
                -128277, -118469, -39195, -97337, 109735, 83913, 52260, 80077,
                -89034, -58082, -61521, -61797, 67318, 40765, 66907, 42534,
                -46268, -32048, -67699, -22618, 28325, 31567, 62927, 3268,
                -16355, -37648, -52137, 13096, 12559, 46773, 36529, -23094,
                -17042, -53636, -19918, 23319, 25984, 52401, 9397, -12216,
                -30391, -39353, -14557, -6876, 16864, 17295, 41683, 21538,
                25339, -426, -69306, -9883, -75492, 10957, -42093, -21263,
                -14468, -11583, -810, -5192,
            ],
            [
                70048685,
                23285982, -7817329, -6743420, 412065, -10581015, 3658875, 2057901, -512859,
                6176359, -2356299, -851164, 519141, -4095043, 1809715, 360626, -470715,
                2917039, -1521359, -115366, 401751, -2171323, 1343829, -19600, -331537,
                1658792, -1224691, 98233, 267921, -1280138, 1139470, -147028, -212326,
                980897, -1072391, 180005, 162320, -730628, 1010550, -203294, -113778,
                514304, -942998, 217421, 63500, -327606, 862321, -219922, -11298,
                172385, -766511, 208468, -39579, -52047, 659374, -183198, 83879,
                -32271, -548865, 147402, -116668, 83578, 444052, -106595, 135281,
                -108618, -352110, 66701, -140091, 115896, 276488, -32279, 134065,
                -113351, -216828, 5545, -121400, 106606, 170156, 13593, 106069,
                -98401, -132677, -26783, -90799, 89130, 101338, 36105, 76683,
                -78002, -74669, -43195, -63560, 64338, 52735, 48785, 50662,
                -48357, -36485, -52677, -37237, 31400, 26891, 53986, 23032,
                -15738, -24199, -51482, -8691, 4143, 27351, 44162, -3892,
                981, -33348, -32492, 11371, 712, 37222, 20320, -10266,
                -5156, -33690, -15479, 867, 3029, 21873, 24814, 8017,
                14457, -11025, -37562, -1924, -37636, 15637, -19595, -5269,
                -5022, -5402, 209, -2802,
            ],
        ],
        [  # x = 0.016, lower and upper vertices
            [
                68911518,
                23893989, -6993101, -6473297, 338132, -10784146, 3152751, 1959184, -521386,
                6271140, -2050534, -826513, 533453, -4172697, 1610796, 367648, -489423,
                2995238, -1391731, -132444, 423647, -2247882, 1260654, -304, -356295,
                1730651, -1173613, 80899, 297690, -1344262, 1113138, -136425, -248081,
                1032759, -1066034, 180276, 201439, -765802, 1018264, -215632, -150982,
                531078, -957174, 239405, 93416, -328136, 875280, -246718, -30545,
                162099, -772520, 234590, -31609, -37901, 655791, -204043, 85291,
                -43589, -536284, 160169, -123844, 87081, 425644, -110697, 143915,
                -101870, -332562, 63660, -146286, 99294, 260771, -25158, 135223,
                -89803, -208884, -1906, -116810, 80632, 171912, 17960, 96971,
                -74925, -143541, -25815, -79935, 72200, 118362, 29262, 67488,
                -69861, -93250, -31649, -59164, 64935, 67722, 34968, 53025,
                -55467, -43459, -39589, -46604, 41374, 23229, 44381, 37815,
                -24519, -9827, -47215, -25622, 8363, 5011, 45628, 10632,
                2857, -8587, -37976, 4450, -5615, 17529, 25317, -14984,
                -260, -25976, -13553, 16655, 8382, 28124, 12517, -11158,
                -6563, -24678, -23658, 8133, -10254, 25157, 8311, 6252,
                10428, -7391, 4211, -2615,
            ],
            [
                69326891,
                22202386, -7907234, -6667806, 1633594, -9523450, 4685951, 2401100, -222595,
                5983065, -2607184, -650709, 93873, -3837080, 1528043, 395521, -178677,
                2857618, -1171783, -187312, 267101, -2174487, 1074753, 133115, -314271,
                1734381, -1096500, 95726, 310676, -1234749, 1064704, -202213, -249342,
                842182, -989103, 300816, 109819, -517079, 811847, -262148, -18040,
                337618, -664412, 220492, -53692, -222960, 531147, -171425, 53877,
                136580, -462405, 157230, -75229, -50859, 382238, -138606, 90003,
                -18271, -303094, 100775, -123842, 44645, 209936, -51210, 122471,
                -41155, -147804, 12610, -106793, 28186, 109600, -4394, 71378,
                -36606, -95129, 5822, -62451, 48557, 68019, -11249, 64482,
                -59223, -29435, -9585, -69920, 41105, -5970, 32828, 59198,
                -11427, 21092, -46963, -36110, -14132, -15654, 39240, 8380,
                17608, -224, -27506, 2497, -13463, 7723, 18406, -6151,
                9168, -9394, -15675, 2922, -11740, 6082, 9529, -14029,
                7692, -14249, 599, 4426, -2424, 7045, -14733, -3517,
                -12042, -350, 3739, -16933, 1739, -17934, 1167, -12544,
                -3729, -3371, -3828, 8693, 1335, 9222, -1254, 6095,
                -189, 1936, -80, 209,
            ],
        ],
        [  # x = 0.033, lower and upper vertices
            [
                67874678,
                24359734, -6507797, -6157376, 327131, -10815471, 2684355, 1774312, -498900,
                6211333, -1595872, -734749, 449884, -4154953, 1137258, 383654, -395405,
                3086983, -942585, -226876, 385711, -2441482, 906648, 107281, -400610,
                1961937, -952086, 17851, 398212, -1541843, 1002937, -135653, -352365,
                1162487, -1006675, 218291, 268172, -843077, 951317, -252293, -172691,
                599794, -858939, 247373, 93090, -426265, 761727, -226103, -40028,
                298261, -679031, 207039, 6310, -191200, 609849, -194904, 22171,
                94030, -541482, 182923, -54018, -10396, 463788, -162413, 87527,
                -50549, -377440, 130871, -114742, 84471, 291980, -93289, 128993,
                -95774, -217840, 57675, -129615, 94168, 159672, -29529, 121287,
                -88381, -115230, 9418, -110011, 82103, 79054, 5693, 99341,
                -74267, -47115, -19304, -89170, 62191, 19211, 32810, 76949,
                -44926, 1616, -44612, -60019, 25036, -11517, 50872, 37847,
                -8315, 8817, -47721, -13522, 1408, 3673, 34641, -6600,
                -7541, -18398, -17472, 16321, 22077, 26785, 7845, -15608,
                -31935, -26834, -16290, 14544, 22723, 29329, 40666, -26377,
                8112, -51486, -54696, 38626, -39320, 81514, -25342, 54576,
                3547, 23307, 551, 4588,
            ],
            [
                64000000,
                18092712, -6358646, -8526845, 1915210, -9119940, 4478495, 2442794, 106224,
                5503702, -2083498, -1034205, 53149, -3718860, 1252106, 499964, -250803,
                2630017, -997354, -177767, 398589, -1834313, 953200, -62316, -411547,
                1210446, -910985, 200596, 334952, -748432, 825269, -262355, -206810,
                428818, -691477, 237215, 123071, -234628, 581810, -223730, -57897,
                92120, -479847, 202880, 16857, 12719, 391391, -173958, 24919,
                -81015, -303834, 156735, -65749, 130010, 209994, -117671, 100291,
                -143317, -121466, 69071, -108267, 131043, 58177, -28093, 106803,
                -106588, -12079, -2879, -88750, 80417, -12977, 24785, 65500,
                -55785, 22758, -31261, -50096, 37379, -30856, 33274, 24928,
                -25799, 26584, -26239, -23223, 17633, -33858, 26808, 14672,
                -6866, 35048, -26975, -9628, -4410, -34382, 28074, 3890,
                15806, 30197, -18620, 815, -18140, -26837, 8715, -10440,
                13575, 19176, -4100, 9862, -10955, -15231, -14726, -4937,
                -2425, 20035, 6607, -13670, -3734, -32704, 5456, 1851,
                12123, 23621, -750, 13635, -6733, -7612, -18321, -14739,
                -12091, 3483, 33512, -4253, 28063, -19017, 18321, -16677,
                -1837, -7310, -1923, -3468,
            ],
        ],
        [  # x = 0.064, lower and upper vertices
            [
                66036046,
                25222654, -5429573, -5372753, 1198360, -10360893, 2661943, 1371298, -643251,
                5727744, -1402814, -541879, 457926, -3806640, 921113, 247587, -479580,
                2755481, -876564, -1673, 504060, -1953033, 946291, -204452, -416481,
                1290831, -921775, 307390, 259404, -805012, 789915, -308423, -127265,
                492353, -641534, 268976, 63784, -285020, 542436, -249307, -30869,
                109961, -468548, 247283, -31185, 42808, 354470, -215957, 119103,
                -131312, -192768, 140635, -174143, 139618, 46902, -61025, 164364,
                -109377, 30967, 17499, -118490, 91189, -53022, -8147, 83098,
                -94584, 65144, 823, -74348, 91412, -91544, 25861, 70160,
                -58104, 114944, -55571, -43983, 10555, -107058, 57953, 5250,
                14990, 74459, -36800, 13620, -14165, -52115, 22382, -9646,
                14428, 50173, -19212, 8221, -22709, -47385, 10169, -11163,
                23165, 40073, -5733, 1202, -26098, -43696, 26914, 6205,
                55782, 43529, -48740, 18599, -90098, -7800, 31540, -53287,
                84086, -45273, 1357, 46174, -54984, 60880, 3806, -4617,
                62437, -34643, -20776, -14283, -88609, 12653, -34192, 16215,
                38136, 14748, 102957, -60997, 57392, -95209, 10099, -24983,
                -8649, 7339, -3271, 4163,
            ],
            [
                64000000,
                19155458, -6071371, -5364267, -3316615, -8716327, -1299763, 2248134, -389523,
                4763102, 474233, -1010439, 453341, -3006051, -312445, 546888, -340967,
                2065610, 253344, -306986, 343185, -1450885, -150572, 139480, -358955,
                1003450, 34280, -12185, 351967, -661133, 65516, -71283, -325446,
                403383, -143875, 126557, 285037, -210009, 196728, -155609, -238222,
                70596, -228541, 166638, 194790, 27680, 246074, -165727, -145147,
                -90940, -243742, 157156, 98823, 129788, 227454, -147525, -64418,
                -155637, -205886, 126308, 30760, 161362, 179017, -112946, -2530,
                -162911, -145412, 95795, -15334, 158556, 115275, -75041, 29708,
                -145741, -87118, 53627, -41309, 126560, 60020, -36912, 48131,
                -106914, -34665, 16336, -50166, 82650, 15107, -1975, 48738,
                -60076, 1130, -13494, -40053, 37556, -8182, 19097, 31455,
                -20850, 13128, -28579, -21335, 3028, -11951, 30982, 13069,
                10617, 10509, -33084, -3934, -21854, -5621, 29020, -9351,
                25725, -3705, -28624, 12292, -32288, 9475, 17201, -13218,
                29140, -9688, -278, 19443, -13420, 11917, -33790, -11730,
                -19244, -201, 42059, 5044, 39346, -6055, 22913, 4445,
                4052, -5700, -280, -410,
            ],
        ],
        [  # x = 0.095, lower and upper vertices
            [
                64335377,
                26286831, -4171048, -4608239, 1712489, -10059651, 2278548, 995434, -820665,
                5304736, -1137346, -369165, 438124, -3472444, 654304, 219942, -398314,
                2535302, -618415, -43517, 385736, -1818044, 647126, -52791, -245739,
                1328203, -530031, -9079, 146347, -1121414, 419649, 64109, -194655,
                1010222, -461091, 2459, 267924, -823285, 561043, -105868, -258171,
                600224, -598830, 161450, 217085, -417941, 605585, -214102, -197277,
                232863, -629504, 302783, 142064, 3289, 605308, -361250, -6947,
                -223696, -464094, 327569, -146607, 342965, 250417, -236358, 247047,
                -369951, -44723, 141103, -302346, 348967, -141326, -34226, 337274,
                -270643, 317781, -97225, -324436, 118072, -441060, 209016, 238051,
                60790, 461677, -254376, -116538, -199669, -399509, 250221, 10220,
                292200, 302639, -228931, 86644, -355820, -172080, 169584, -188138,
                358543, 176, -49187, 246562, -262771, 151809, -78221, -210777,
                116087, -205442, 140749, 122109, -2728, 176777, -155528, -58244,
                -75929, -139622, 178081, 14318, 168286, 99121, -177019, 55205,
                -237663, -16783, 86814, -105266, 198119, -54450, 41480, 61020,
                -77007, 19186, -102245, 14883, -22738, 75237, 160135, 20623,
                159590, -57957, 44257, -14426,
            ],
            [
                64000000,
                20283749, -5559179, -4300651, -5821572, -9101295, -4592170, 738980, -210325,
                3051334, 2844434, -927996, 78171, -1784053, -1762946, 235408, -741034,
                583821, 787055, -590213, 487298, -636622, -167883, 214785, -230150,
                465156, 162581, -109079, 356380, -252708, 61961, 11950, -278726,
                145091, -153637, 84836, 356200, 5763, 308407, -26315, -307276,
                26792, -420686, 82783, 217911, -28606, 396647, -116748, -219292,
                -6488, -402428, 94460, 156060, -15259, 370527, -133576, -130664,
                -20577, -322526, 134688, 118525, 47442, 298396, -112142, -62004,
                -36800, -245155, 109577, 49014, 50155, 203286, -102932, -25489,
                -59222, -160071, 86998, 949, 60559, 116914, -72518, 9899,
                -62387, -84928, 51522, -9601, 57467, 67922, -33966, 20089,
                -44350, -44735, 13040, -43743, 22455, 10169, -17780, 29922,
                -30128, 5190, -3570, -10412, 22015, 5457, 17693, 22463,
                207, 4906, -19707, -21415, -10723, -17217, 35000, 38977,
                33200, 39424, -20120, -26882, -22283, -48475, 19736, -32719,
                365, 1183, -11409, 9505, -2350, 1021, -21910, -31776,
                -30622, -13653, -13048, -16230, -6441, 635, 13591, -18055,
                5028, -16723, 7321, -3073,
            ],
        ],
        [  # x = 0.13, lower and upper vertices
            [
                64000000,
                29157988, -2553035, -3179693, 1942106, -9685364, 1114898, 886415, -942595,
                5328117, -319607, -424252, 662789, -3691314, 256175, 170794, -721806,
                2650519, -592066, 189937, 676819, -1666604, 794446, -403802, -404411,
                929729, -675373, 363479, 158776, -558396, 488178, -269795, -84547,
                345554, -423418, 264329, 55821, -112334, 381074, -265210, 37930,
                -79912, -244387, 185366, -129264, 137006, 82165, -82195, 137954,
                -114410, 3101, 30672, -104546, 103349, -34655, -6310, 90272,
                -93814, 72593, -34078, -75114, 46384, -96327, 64522, 26930,
                7006, 66789, -52439, 22505, -20656, -14852, 27331, -37154,
                16191, -14507, -23024, 40664, -28995, 38264, 16729, -60216,
                36049, -83725, 14948, 68391, -8521, 119693, -38734, -40181,
                -19620, -111696, 24465, 12077, 9782, 93703, -8419, -19967,
                3872, -108736, 30314, 28975, 26129, 123569, -55160, 4437,
                -66896, -86065, 32468, -45420, 57576, 27967, 8355, 35295,
                -20528, -20142, -4791, 7064, 27261, 55963, -34842, -22433,
                -81779, -73563, 57665, 7996, 128117, 61439, -36952, 2001,
                -121583, -59225, -43386, 31827, 19661, 107706, 112933, 77197,
                118487, 10072, 26800, -805,
            ],
            [
                64000000,
                21550058, -4905451, -2423518, -6127148, -8104841, -6456875, 865633, -470856,
                2197312, 3327633, -597732, -44909, -867045, -2180946, 275441, -825837,
                -103372, 672086, -630996, 400958, -302215, 4416, 218148, -366652,
                234244, -158301, -298099, 251186, -403808, 258555, 6936, -179354,
                266967, -138908, -24011, 274452, -181190, 253616, -53725, -194345,
                125745, -231564, 51946, 223888, -77677, 285853, -53942, -126256,
                93242, -237795, 91012, 120886, -40097, 205857, -79052, -80382,
                25623, -176089, 102867, 85376, 24297, 162955, -69537, -65820,
                -19905, -163275, 72751, 49754, 25128, 142328, -50824, -28243,
                -12106, -120669, 56910, 15560, 18214, 89136, -38288, -12846,
                -14617, -75325, 32211, 2844, 12035, 53170, -22525, 6122,
                -9479, -32334, 21035, -15923, 13727, 10086, -26949, 8726,
                -30678, -2956, 11319, -9057, 26365, 5775, -5783, 6421,
                -20175, -5859, -13479, -19979, -2621, -5479, -2806, 31595,
                -948, 32725, -17157, -12493, -3484, -21012, 1944, 7456,
                -6526, 19090, -5930, 21025, 15715, 11056, -15710, 5200,
                -17589, 4823, -25468, -6396, -12916, 6624, -6036, -11086,
                -4710, -6387, 2101, -3738,
            ],
        ],
    ],
}
# fmt: on


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--bigint"]):
        raise SystemExit("Usage: python3 verify.py [--bigint]")
    four_balls()
    eight_balls()
