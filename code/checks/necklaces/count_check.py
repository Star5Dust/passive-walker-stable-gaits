# -*- coding: utf-8 -*-
"""count_check.py -- combinatorial check for sec_strata.tex (Proposition prop:Wcode, Lemma lem:count, Table tab:F).

Only combinatorics of binary words; nothing about the walker is computed here.

A cyclic binary word c of length q (bit i of the integer = symbol c_i, successor of position i is i+1 mod q):
  z(c)  = number of symbols 0;
  nu(c) = number of symbols 1 such that the number of symbols 0 between it and the cyclically next symbol 1
          is even (0 allowed; for a single 1 this number is q-1);  nu(0...0) = 0.
  F(q)  = number of primitive necklaces of length q with z odd and nu < q/3   (3*nu < q in integers).
  ell(n)= number of primitive necklaces of length n with an odd number of symbols 1
        = (1/n) sum_{d | n, d odd} mu(d) 2^(n/d-1).

Checks (each is an assert; the script stops at the first failure):
  A. brute force over all 2^q words, q = 1..QMAX: number of primitive necklaces, of those with z odd, F(q),
     number with z odd and nu = 0 (must be ell(q/2) for even q and 0 for odd q >= 3), F(q) by nu-level.
  B. Lemma lem:count(1): F(2) = 1, F(3) = 0, F(q) >= 1 for q >= 4; words 0^(q-1)1 (q even) and 0^(q-2)11 (q odd >= 5).
  C. Lemma lem:count(2): block words.  All concatenations of k = floor(q/3)+1 blocks from {00, 01} (odd number of 01)
     and m = q-2k blocks "1": their number is C(q-k,k) 2^(k-1), they are pairwise different, z is odd, nu = m < q/3;
     F(q) >= (C(q-k,k) 2^(k-1) - 2^(q/2+1)) / q;  C(q-k,k) 2^(k-1) >= 2^(q-2)/q for q >= 6;  F(q) >= 2^(q-3)/q^2 for q >= 16.
  D. F(q) <= 2^q / q.

Run:  python -B count_check.py [QMAX]      (default QMAX = 20; a few seconds, one process, about 100 MB at QMAX = 20)
"""
import sys, itertools
from fractions import Fraction
from math import comb
import numpy as np

QMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 20

def mobius(n):
    res, p = 1, 2
    while p * p <= n:
        if n % p == 0:
            n //= p
            if n % p == 0:
                return 0
            res = -res
        p += 1
    return -res if n > 1 else res

def ell(n):
    s = sum(mobius(d) * 2 ** (n // d - 1) for d in range(1, n + 1, 2) if n % d == 0)
    assert s % n == 0
    return s // n

def nu_word(bits):
    """nu of a cyclic word given as a list of 0/1, straight from the definition (pure Python)."""
    q = len(bits)
    if 1 not in bits:
        return 0
    cnt = 0
    for i in range(q):
        if bits[i] == 1:
            g, j = 0, (i + 1) % q
            while bits[j] == 0:
                g += 1
                j = (j + 1) % q
            if g % 2 == 0:
                cnt += 1
    return cnt

def is_primitive(bits):
    q = len(bits)
    return all(bits[d:] + bits[:d] != bits for d in range(1, q))

def brute(q):
    n = 1 << q
    mask = n - 1
    w = np.arange(n, dtype=np.int64)
    rots = [w]
    for j in range(1, q + 1):                      # rots[j]: bit t = symbol c_{t+j mod q}
        rots.append(((w >> j) | (w << (q - j))) & mask)
    prim = np.ones(n, dtype=bool)
    mn = w.copy()
    for j in range(1, q):
        prim &= rots[j] != w
        np.minimum(mn, rots[j], out=mn)
    rep = prim & (mn == w)                         # one representative of each primitive necklace
    ones = np.zeros(n, dtype=np.int64)
    for i in range(q):
        ones += (w >> i) & 1
    zeros = q - ones
    even_pos = sum(1 << t for t in range(0, q, 2))  # mask of even positions
    nu = np.zeros(n, dtype=np.int64)
    for i in range(q):
        x = rots[i + 1] if i + 1 < q else w        # symbols after position i
        low = x & (-x)                             # lowest set bit: position = number of zeros before the next 1
        nu += ((w >> i) & 1) * ((low & even_pos) != 0)
    flip = rep & (zeros % 2 == 1)
    level = np.bincount(nu[flip], minlength=q + 1)
    return int(rep.sum()), int(flip.sum()), [int(v) for v in level]

print("count_check.py  QMAX =", QMAX)
print()
print("A. brute force.  columns: q, primitive necklaces, with z odd, F(q), with z odd and nu=0, ell(q/2), z-odd necklaces by nu = 0,1,2,...")
F = {}
for q in range(1, QMAX + 1):
    total, flips, level = brute(q)
    Fq = sum(v for m, v in enumerate(level) if 3 * m < q)
    F[q] = Fq
    # total number of primitive necklaces: (1/q) sum_{d|q} mu(d) 2^(q/d)
    assert total == sum(mobius(d) * 2 ** (q // d) for d in range(1, q + 1) if q % d == 0) // q
    if q % 2 == 0:
        e = ell(q // 2)
        assert level[0] == e, (q, level[0], e)
    else:
        e = "-"
        assert level[0] == (1 if q == 1 else 0)
    assert sum(level) == flips
    while level and level[-1] == 0:
        level.pop()
    print("%3d %7d %7d %7d %6d %6s   %s" % (q, total, flips, Fq, level[0] if level else 0, e, level))
    # small cross-check of the vectorised nu against the pure-Python definition
    if q <= 12:
        lv = [0] * (q + 1)
        for v in range(1 << q):
            bits = [(v >> i) & 1 for i in range(q)]
            if is_primitive(bits) and min(((v >> j) | (v << (q - j))) & ((1 << q) - 1) for j in range(q)) == v \
               and (q - sum(bits)) % 2 == 1:
                lv[nu_word(bits)] += 1
        while lv and lv[-1] == 0:
            lv.pop()
        assert lv == level, (q, lv, level)
print("   ell(1..10) =", [ell(n) for n in range(1, 11)])
print("   A passed (necklace totals, nu=0 level = ell(q/2) for even q and 0 for odd q>=3, pure-Python cross-check for q<=12)")
print()

print("B. small periods and the two explicit words")
assert F[2] == 1 and F[3] == 0
for q in range(4, QMAX + 1):
    assert F[q] >= 1
    if q % 2 == 0:
        bits = [0] * (q - 1) + [1]
        assert is_primitive(bits) and (q - 1) % 2 == 1 and nu_word(bits) == 0
    else:
        bits = [0] * (q - 2) + [1, 1]
        assert is_primitive(bits) and (q - 2) % 2 == 1 and nu_word(bits) == 1 and 3 * 1 < q
assert nu_word([0, 1, 1]) == 1 and nu_word([0, 0, 1]) == 1 and nu_word([0, 1, 1, 1]) == 2 and nu_word([1]) == 1
print("   F(2) = 1, F(3) = 0, F(q) >= 1 for 4 <= q <= %d; 0^(q-1)1: nu=0; 0^(q-2)11: nu=1; 011: nu=1; 001: nu=1; 0111: nu=2; 1: nu=1   passed" % QMAX)
print()

print("C. block words.  columns: q, k, m, number of block words A(q), F(q), lower bound (A - 2^(q/2+1))/q, 2^(q-3)/q^2")
for q in range(4, QMAX + 1):
    k = q // 3 + 1
    m = q - 2 * k
    assert m >= 0 and 3 * m < q
    words = set()
    cnt = 0
    for pos in itertools.combinations(range(k + m), k):          # places of the blocks of length two
        posset = set(pos)
        for choice in itertools.product((0, 1), repeat=k):        # 0 -> block 00, 1 -> block 01
            if sum(choice) % 2 == 0:
                continue
            it = iter(choice)
            bits = []
            for b in range(k + m):
                if b in posset:
                    bits += [0, 1] if next(it) else [0, 0]
                else:
                    bits += [1]
            assert len(bits) == q
            cnt += 1
            words.add(tuple(bits))
            if cnt % 97 == 1 or q <= 12:                          # nu and z: all words for q<=12, a sample beyond
                assert (q - sum(bits)) % 2 == 1 and nu_word(bits) == m
    A = comb(q - k, k) * 2 ** (k - 1)
    assert cnt == A and len(words) == A
    lbf = (A - 2 ** (q / 2 + 1)) / q
    assert F[q] >= lbf
    if q >= 6:
        assert A * q >= 2 ** (q - 2)
    b2 = 2 ** (q - 3) / q ** 2
    if q >= 16:
        assert F[q] >= b2
        assert 2 ** (q - 2) / q >= 2 ** (q / 2 + 2)
    print("%3d %3d %3d %9d %8d %12.2f %12.2f" % (q, k, m, A, F[q], lbf, b2))
print("   C passed (count, distinctness, z odd, nu = m < q/3, three inequalities)")
print()

print("D. upper bound and rate.  columns: q, F(q), 2^q/q, log(F(q))/q, log 2 = %.6f" % np.log(2))
for q in range(2, QMAX + 1):
    assert F[q] * q <= 2 ** q
    print("%3d %8d %12.1f %10.6f" % (q, F[q], 2 ** q / q, (np.log(F[q]) / q) if F[q] > 0 else float("nan")))
print("   D passed")
print()
print("ALL CHECKS PASSED")
