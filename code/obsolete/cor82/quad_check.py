"""Exact rational / interval-free checks of the elementary facts about f_a(x)=1-a x^2 used in the text.
Run:  python -B quad_check.py    (instant; do not use -O)
"""
from fractions import Fraction as Fr
import math
c = lambda a: a*(a-1)**2 + a - 2                      # critical relation f_a^3(0) = p_a  <=>  c(a)=0 with p_a=a-1
lo, hi = Fr(154, 100), Fr(155, 100)
assert c(lo) < 0 < c(hi)                              # sign change on [1.54,1.55]
# c'(a) = (a-1)^2 + 2a(a-1) + 1 > 0 for a>1  -> unique root a_* in (1.54,1.55)
# trapping: f_a([-1.1,1.1]) = [1-1.21a, 1] subset (-1.1,1.1) for a<=1.55
assert 1 - Fr(121, 100)*hi > -Fr(11, 10)
# ellipse D={(x/1.1)^2+(y/0.1)^2<=1} contains the box [0.49,0.60]x[-0.05,0.05] and the segment [-0.8755,1]x{0}
assert (Fr(60, 100)/Fr(11, 10))**2 + (Fr(5, 100)/Fr(1, 10))**2 < 1
assert (Fr(8755, 10000)/Fr(11, 10))**2 < 1 and (1/Fr(11, 10))**2 < 1
# positive fixed point p_a in (0.54,0.55) on [1.54,1.55]:  g(p)=a p^2+p-1 changes sign
for a in (lo, hi):
    assert a*Fr(54, 100)**2 + Fr(54, 100) - 1 < 0 < a*Fr(55, 100)**2 + Fr(55, 100) - 1
# expansion on the box |x-p_a|<=0.05:  |f_a'(x)| = 2a|x| >= 2*1.54*0.49 > 1.5
assert 2*lo*Fr(49, 100) > Fr(3, 2)
# inverse branch h_a(x)=sqrt((1-x)/a) on [0,1/sqrt a]: |h'| <= 1/(2 sqrt(a-sqrt a)) < 1  <=>  4(a-sqrt a) > 1
for a in (lo, hi):
    assert 4*(float(a) - math.sqrt(float(a))) > 1.15  # floating, margin 15%; exact: a - 1/4 > sqrt a <=> (a-1/4)^2 > a
    assert (a - Fr(1, 4))**2 > a
# numbers quoted in the text (floating)
a = 1.5
for _ in range(60):
    a -= c(a)/((a-1)**2 + 2*a*(a-1) + 1)
p = a - 1
print("a_* = %.10f  p_* = %.10f  |f'(p_*)| = %.6f" % (a, p, 2*a*p))
print("(f^3)''(0) = 8 a^3 (a-1) = %.6f" % (8*a**3*(a-1)))
print("d/da[f_a^3(0)-p_a] = %.6f" % (-(a-1)**2 - 2*a*(a-1) + p*p/(1+2*a*p)))
print("PASS")
