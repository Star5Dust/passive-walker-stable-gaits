import os

for k in ("OPENBLAS", "OMP", "MKL", "NUMBA"):
    os.environ[k + "_NUM_THREADS"] = "1"
import numpy as np, time, sys, itertools, math
from numba import njit

d = 4
dim = 3
ex = np.array(
    [p for i in range(d + 1) for p in itertools.product(range(i + 1), repeat=dim) if sum(p) == i],
    dtype=np.int64,
)
m = len(ex)
idx = {tuple(p): i for i, p in enumerate(ex)}
from fractions import Fraction as F
from pathlib import Path
import hashlib, io, json, scipy, numba

if not __debug__:
    raise RuntimeError("Assertions required")
np.seterr(all="raise")
root = Path(__file__).resolve().parent
sha = "af58e0e871c6182fcd3e4b697450cedcaac1672c49d5b98013098800e997a234"
lo = np.array([0.19, 0.016, 0.97])
wid = np.array([0.13, 0.093, 0.19])
limits = (410, 1030, 1880)
target = 3


def log(tag, **fields):
    print(tag, json.dumps(fields, allow_nan=False, default=lambda a: a.tolist()), flush=True)


# Common input: verify the exact bytes used below.
def load(raw):
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == sha, "SHA-256"
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        assert all(np.isfinite(data[k]).all() for k in data)
        K, C, W, P = (data[k] for k in ("keys", "c", "w", "p"))
    assert P.shape == (1053, 2, 41) and K.shape == (1053, 6)
    assert (abs(P[:, :, :m]).sum(2) + P[:, :, -1] < 1 - 1e-12).all()
    assert (P[:, :, -1] >= 0).all() and W.min() > 0.00098 and W.max() < 0.04
    D = K[:, 3:].max(0)
    Q = np.full(tuple(D), -1, dtype=np.int64)
    for q, k in enumerate(K):
        assert not (D % k[3:]).any()
        h = D // k[3:]
        a = k[:3] * h
        block = Q[tuple(slice(i, i + j) for i, j in zip(a, h))]
        assert block.size == h.prod() and (block == -1).all()
        block[:] = q
    assert Q.min() >= 0
    return (Q, C, W, P), digest


# Exact slice endpoints; padded normalized domain checked again in boxeval.
def select(data, l, u):
    Q, C, W, P = data
    z = Q.shape[2]
    i = int(((l + u) / 2 - F(97, 100)) * z / F(19, 100))
    assert 0 <= i < z and F(97, 100) + F(19 * i, 100 * z) <= l <= u <= F(97, 100) + F(
        19 * (i + 1), 100 * z
    )
    return Q[:, :, i], C, W, P


# Closed target indices in half-open storage.
@njit
def span(left, right, n):
    return max(0, min(n, math.ceil(left) - 1)), max(0, min(n, math.floor(right) + 1))


# Evaluation of values and derivatives on sub-boxes (Appendix B of the paper), total degree four.
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

pairs = np.array(
    [
        (i, j, idx[tuple(a - b)], math.prod(math.comb(int(x), int(y)) for x, y in zip(a, b)))
        for i, a in enumerate(ex)
        for j, b in enumerate(ex)
        if np.all(a >= b)
    ]
)


@njit
def boxeval(p, c, w, C, W):
    for j in range(3):
        if not (math.isfinite(W[j]) and W[j] > 0 and w[j] >= 0):
            raise ValueError("invalid width")
    for l in range(2):
        if not (math.isfinite(p[l, -1]) and p[l, -1] >= 0):
            raise ValueError("invalid remainder")
    t = (c - C) / W
    h = (w + 1e-14) / W
    if not np.min(h) > 0:
        raise ValueError("invalid normalized width")
    if not np.max(np.abs(t) + h) < 0.73999:
        raise ValueError("domain")
    U = np.ones(m)
    V = np.ones(m)
    for i in range(m):
        for j in range(3):
            for k in range(ex[i, j]):
                U[i] *= t[j]
                V[i] *= h[j]
    B = np.zeros((2, 3, 2))
    for l in range(2):
        z = np.zeros(m)
        for i, j, k, f in pairs:
            z[j] += p[l, i] * U[k] * f
        B[l, 0, 0] = z[0]
        B[l, 0, 1] = p[l, -1] + 1e-11
        for i in range(1, m):
            B[l, 0, 1] += abs(z[i]) * V[i]
        for j in range(2):
            B[l, j + 1, 0] = z[3 - j] / W[j]
            e = p[l, -1] / 0.26 + 1e-10
            for i in range(4, m):
                if ex[i, j]:
                    e += abs(z[i]) * ex[i, j] * V[i] / h[j]
            B[l, j + 1, 1] = e / W[j]
    return B


@njit
def batch(I, n, s, ds, Q, C, W, P):
    L = np.empty_like(I)
    U = np.empty_like(I)
    B = np.empty((len(I), 2, 3, 2))
    for h in range(len(I)):
        a, b = I[h]
        q = Q[a * Q.shape[0] // n, b * Q.shape[1] // n]
        c = np.array([0.19 + 0.13 * (a + 0.5) / n, 0.016 + 0.093 * (b + 0.5) / n, s])
        w = np.array([0.065 / n, 0.0465 / n, ds])
        B[h] = boxeval(P[q], c, w, C[q], W[q])
        for j in range(2):
            B[h, j, 0, 1] += 1e-10
            y, e = B[h, j, 0]
            left = (y - e - lo[j]) * n / wid[j]
            right = (y + e - lo[j]) * n / wid[j]
            if not (-(2.0**63) <= left <= right < 2.0**63):
                raise ArithmeticError("invalid grid bounds")
            L[h, j], U[h, j] = span(left - 1e-9, right + 1e-9, n)

    return L, U, B


def graph(n, I, L, U):
    count = (U - L).prod(1)
    s = np.repeat(np.arange(len(I)), count)
    k = np.arange(len(s)) - np.repeat(count.cumsum() - count, count)
    w = (U - L)[s, 1]
    dest = (L[s, 0] + k // w) * n + L[s, 1] + k % w
    ids = I[:, 0] * n + I[:, 1]
    t = np.searchsorted(ids, dest).clip(0, len(ids) - 1)
    ok = ids[t] == dest
    A = csr_matrix((np.ones(ok.sum()), (s[ok], t[ok])), shape=(len(I),) * 2)
    return A


coef = [
    [0.2507425, -0.0006493, -0.0000267],
    [0.04024655, -0.0010749, -0.0000474],
    [0.54747, -0.06766, 0.01353, -0.00742, 0.00352],
    [10.45, -3.45, 1.55, -0.55],
    [24.0, -6.5, 2.5],
]


def chart(s):
    return [np.polynomial.polynomial.polyval((s - 1.065) / 0.095, v) for v in coef]


eps = 0.00032


# A4,A6,B5: same clipped chart for both signs.
def cut(I, B, n, s, ds):
    r = 0.016 + 0.093 * (I[:, 1] + 0.5) / n
    dr = 0.0465 / n + 1e-10
    y, b = B[:, :, 0, 0].T
    dy, db = B[:, :, 0, 1].T
    assert ((y - dy > 0.1) & (y + dy < 0.4)).all()
    a, h, f, g, k = chart(s)
    v = np.clip(y - a, -0.0045, 0.023)
    dt = dy + 0.008 * ds + 1e-10
    u = b - h + f * v - g * v * v / (1 + k * v)
    du = db + 0.013 * ds + 0.9 * dt + (1.4 * abs(v) + 200 * v * v) * ds + 1e-9
    assert np.isfinite([r, u, du]).all()
    return r - dr, r + dr, u - du, u + du


def minimum(a):
    return a.min() if a.size else None


# A1-5,B1: only cyclic cells are subdivided.
def refine(data, l, u, left):
    s = float((l + u) / 2)
    ds = float((u - l) / 2)
    model = select(data, l, u)
    I = np.indices((64, 64)).reshape(2, -1).T
    rows = []
    for j in range(6, 14 if left else 10):
        n = 2**j
        assert all(n % d == 0 for d in model[0].shape)
        L, U, B = batch(I, n, s, ds, *model)
        assert np.isfinite(B).all() and (B[:, :, :, 1] >= 0).all()
        A = graph(n, I, L, U)
        count, c = connected_components(A, connection="strong")
        cyc = (np.bincount(c)[c] > 1) | (A.diagonal() > 0)
        J = I[cyc]
        gap = min(J.min(), n - 1 - J.max())
        row = dict(
            n=n,
            input=len(I),
            cyclic=len(J),
            gap=gap,
            scc=count,
            cyclic_scc=len(np.unique(c[cyc])),
            removed_scc=0,
            removed=0,
        )
        rows.append(row)
        keep = cyc
        assert gap > 0, "boundary"
        if left:
            rl, rh, ul, uh = cut(I, B, n, s, ds)
            mr = 0.05 - rh
            mu = -eps - uh
            mixed = np.bincount(c, weights=(mr <= 0) & (mu <= 0), minlength=count) > 0
            drop = cyc & ~mixed[c]
            keep = cyc & mixed[c]
            H = keep & ((rl < 0.05) | (ul < eps))
            seq = [H.sum()]
            for _ in range(2):
                H = H & ((A @ H) > 0)
                seq.append(H.sum())
            row.update(
                removed_scc=len(np.unique(c[drop])),
                removed=drop.sum(),
                remaining=keep.sum(),
                r_slack=minimum(mr[drop & (mr > 0)]),
                u_slack=minimum(mu[drop & (mu > 0)]),
                either=minimum(np.maximum(mr, mu)[drop]),
                H=seq,
            )
            log("A", **row)
            if not H.any():
                assert seq[target - 1] == 0, "H target"
                return rows
        elif j == 9:
            return J, B[cyc], cut(J, B[cyc], n, s, ds), rows
        I = (I[keep, None, :] * 2 + np.array([[0, 0], [0, 1], [1, 0], [1, 1]])).reshape(-1, 2)
        I = I[np.lexsort((I[:, 1], I[:, 0]))]
    raise ArithmeticError("H3 nonempty at 8192")


def endpoint(data):
    s = F((11 / 12) ** (1 / 3))
    l, u = s - F(1, 10**15), s + F(1, 10**15)
    assert l**3 < F(11, 12) < u**3
    log("cube_slack", lower=str(F(11, 12) - l**3), upper=str(u**3 - F(11, 12)))
    return refine(data, l, u, True)


# B2-5: determinant in (x,r), main eq:det.
def area(data):
    maxima = np.zeros(3)
    winners = np.full(3, -1)
    gaps = []
    seams = []
    angles = []
    for i in range(64):
        l = F(97, 100) + F(19 * i, 6400)
        u = l + F(19, 6400)
        I, B, (rl, rh, ul, uh), rows = refine(data, l, u, False)
        gaps.append(rows[-1]["gap"])
        x, r = (lo[:2] + (I + 0.5) * wid[:2] / 512).T
        y, e = B[:, 0, 0].T
        b, h = B[:, 1, 0].T
        a, da = B[:, 0, 1].T
        z, dz = B[:, 0, 2].T
        t = 2 * r / x
        dt = (0.093 + 0.13 * t) / (512 * x - 0.065)
        ratio = (x + 0.065 / 512) / (y - e)
        assert (
            (abs(a) + da < 700)
            & (abs(z) + dz < 3900)
            & (t < 1.15)
            & (dt < 0.0026)
            & (ratio * ratio < 10.3)
        ).all()
        base = (abs(a - z * t) + da + dz * t + dt * (abs(z) + dz)) * ratio * ratio + 1e-8
        v = 2 * float(l) * (y - e) - 1e-12
        top = 2 * float(u) * (y + e) + 1e-12
        assert ((0 < v) & (v <= top) & (top < 1) & (base < 54000)).all()
        w = v - v * v * v / 6
        D = base * (1 - w * w) + 1e-7
        assert np.isfinite([v, top, base, D]).all()
        high = rh >= 0.05
        masks = [rl <= 0.05, high & (b - h - 1e-10 <= 0.05), high & (b + h + 1e-10 >= 0.05)]
        assert np.logical_or.reduce(masks).all()
        seam = (ul[masks[2]] - eps).min()
        assert seam > 0, "11 u"
        seams.append(seam)
        angles.append([v.min(), top.max()])
        records = []
        for j, mask in enumerate(masks):
            ids = np.flatnonzero(mask)
            p = ids[D[ids].argmax()]
            if D[p] > maxima[j]:
                maxima[j], winners[j] = D[p], i
            records.append(
                dict(
                    size=len(ids), D=D[p], cell=I[p], width=2 * B[p, :, 0, 1], angle=[v[p], top[p]]
                )
            )
        log(
            "B",
            slice=i,
            levels=rows,
            angle=angles[-1],
            u_slack=seam,
            max_width=2 * B[:, :, 0, 1].max(0),
            classes=records,
        )
    slack = [float(F(k, 1000) - F(d)) for k, d in zip(limits, maxima)]
    log(
        "B_max",
        D=maxima,
        slices=winners,
        slack=slack,
        gap=min(gaps),
        u_slack=min(seams),
        angle_slack=[min(v for v, t in angles), 1 - max(t for v, t in angles)],
    )
    assert min(slack) >= 0, "class limit"
    return slack


# B4-5: exact decimal inequalities, including an independent chart bound.
def paper():
    a, b, c = map(lambda n: F(n, 1000), (410, 1030, 1880))
    assert a * b == F(42230, 100000) and a * b * c == F(793924, 1000000)
    assert a <= b and c * c >= a * b and a * b * c < F(4, 5)
    H, f, g, k = [[F(str(x)) for x in row] for row in coef[1:]]

    def norm(row):
        return sum(map(abs, row))

    assert all(row[0] > norm(row[1:]) for row in (f, g, k))
    assert norm(k) <= 33 and norm(g) <= 16 and norm(f) < F(64, 100)
    t = F(45, 10000)
    assert f[0] - norm(f[1:]) > 16 * F(23, 1000)
    margin = F(1, 20) - norm(H) - F(64, 100) * t - 16 * t * t / (1 - 33 * t) - F(32, 100000)
    assert margin > 0
    log("paper", slack=list(map(float, [b - a, c * c - a * b, F(4, 5) - a * b * c, margin])))


# C: enumerate Lyndon representatives by extending prefixes of periodic words.
def necklaces(n):
    a = [0] * (n + 1)

    def visit(i, p):
        if i > n:
            if p == n:
                yield "".join(map(str, a[1:]))
            return
        a[i] = a[i - p]
        yield from visit(i + 1, p)
        if not a[i - p]:
            a[i] = 1
            yield from visit(i + 1, i)

    yield from visit(1, 1)


def outside(word):
    p = word.index("1")
    return sum(len(z) % 2 == 0 for z in (word[p + 1 :] + word[:p]).split("1"))


def counts():
    odd = {}
    for q in range(1, 21):
        total = odd[q] = f = zero = 0
        for w in necklaces(q):
            total += 1
            odd[q] += w.count("1") % 2
            if q > 1 and w.count("0") % 2:
                n = outside(w)
                f += 3 * n < q
                zero += n == 0
        if q == 1:
            sizes = {1: total}
            continue
        sizes[q] = total
        assert sum(d * sizes[d] for d in sizes if q % d == 0) == 2**q
        assert zero == (0 if q % 2 else odd[q // 2]), "N=0"
        tests = 0
        if q >= 4:
            k = q // 3 + 1
            m = q - 2 * k
            assert 0 <= 3 * m < q and f > 0
            for pos in itertools.combinations(range(k + m), k):
                for bits in itertools.product(("00", "01"), repeat=k):
                    if bits.count("01") % 2:
                        blocks = ["1"] * (k + m)
                        for j, b in zip(pos, bits):
                            blocks[j] = b
                        word = "".join(blocks)
                        assert len(word) == q and word.count("0") % 2 and outside(word) == m
                        tests += 1
            assert tests == math.comb(k + m, k) * 2 ** (k - 1)
        log("C", q=q, F=f, N0=zero, blocks=tests)


def main(mode):
    global limits, target
    start = time.perf_counter()
    raw = (root.parent / "thm1_stable_gaits" / "logs" / "map.npz").read_bytes()
    if mode == "hash":
        raw = bytes([raw[0] ^ 1]) + raw[1:]
    data, digest = load(raw)
    if mode == "H2":
        target = 2
    if mode == "limit":
        limits = (410, 1030, 1800)
    assert mode in ("normal", "hash", "H2", "limit")
    assert span(2.0, 2.0, 8) == (1, 3) and span(0.0, 8.0, 8) == (0, 8)
    cover = [F(11, 12) - F(97, 100) ** 3, F(116, 100) ** 3 - F(14, 9)]
    assert min(cover) > 0
    log(
        "start",
        mode=mode,
        sha256=digest,
        coverage=list(map(str, cover)),
        versions=[sys.version, np.__version__, scipy.__version__, numba.__version__],
    )
    rows = endpoint(data)
    slack = area(data)
    counts()
    paper()
    log(
        "pass",
        A=rows[-1],
        min_gap_A=min(r["gap"] for r in rows),
        B_slack=slack,
        C_rows=19,
        seconds=time.perf_counter() - start,
        sha256=digest,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        from contextlib import redirect_stdout

        with (root / "run.log").open("w", encoding="utf8") as stream, redirect_stdout(stream):
            main("normal")

