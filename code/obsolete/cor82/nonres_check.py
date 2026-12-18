"""Exact-integer check of the non-resonance lemma (Lemma on rational brackets).
Uses only the certified multiplier intervals quoted in the tangency certificate:
  P1: |mu_s| in [0.166744812, 0.166744828], |mu_u| in [1.642249141, 1.642249159]
  P2: |mu_s| in [0.04697732 , 0.04697748 ], |mu_u| in [1.69299387 , 1.69299413 ]
Claim: a/b < rho < c/d with bc-ad=1, rho=log(1/s)/log(u), for every (s,u) in the box.
  rho > a/b  <=  s_plus^b  * u_plus^a  < 1
  rho < c/d  <=  s_minus^d * u_minus^c > 1
Run:  python -B nonres_check.py     (well under one second; do not use -O)
"""
from fractions import Fraction as Fr
from math import gcd

def bracket(name, s_lo, s_hi, u_lo, u_hi, den, a, b, c, d):
    # endpoints are integers over the common denominator `den`
    assert 0 < s_lo <= s_hi < den < u_lo <= u_hi
    assert s_hi**b * u_hi**a < den**(a + b), "lower bracket fails"
    assert s_lo**d * u_lo**c > den**(c + d), "upper bracket fails"
    assert b*c - a*d == 1
    # dissipation and its square, on the whole box
    assert s_hi*u_hi < den*den
    # brute-force confirmation of the lemma: no fraction m/l strictly inside with m+l < a+b+c+d
    lo, hi = Fr(a, b), Fr(c, d)
    bound = a + b + c + d
    for l in range(1, bound):
        m0 = (a*l)//b + 1                 # smallest m with m/l > a/b
        if Fr(m0, l) < hi:
            assert m0 + l >= bound, (m0, l)
    print(name, ": %d/%d < rho < %d/%d ; any resonance u^m s^l = 1 has m+l >= %d" % (a, b, c, d, bound))
    return bound

b1 = bracket("P1", 166744812, 166744828, 1642249141, 1642249159, 10**9, 408, 113, 65, 18)
b2 = bracket("P2", 4697732, 4697748, 169299387, 169299413, 10**8, 424, 73, 273, 47)
assert b1 == 604 and b2 == 817
# Sternberg-type order: U != U^i S^j and S != U^i S^j for 2 <= i+j <= bound  (see the text)
print("non-resonance of the signed multipliers holds for 2 <= i+j <=", b1, "(P1) and", b2, "(P2)")
print("PASS")
