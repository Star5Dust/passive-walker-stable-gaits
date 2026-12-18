"""Inclusion check for Theorem 7.1 (n = 1): the period-one saddle of the tangency
certificate lies in the inner block L_gamma of Section 3 (see Lemma SM2.2), hence it is the gait p_gamma.

Input (read only):
  thm4_tangencies/snapshot/snapshot/logs/fold1.npz   fields x (row 0 = x_0) and g
What is checked, in ball arithmetic (python-flint / Arb, 106 bits), for ALL
  gamma in [g - 3e-14, g + 3e-14]                    (cl(I_1), Proposition SM2.1)
  (theta, theta') with max-norm distance <= 5e-11 from x_0   (item (C1) of Proposition SM2.1):
  1. theta > 0, theta' < 0, 0.0165 < gamma < 0.028, |s_hat| < 1, where s = (gamma/0.018)^(1/3);
  2. (x, r) of (2.3) of the main text lies in the interior of R = [0.19,0.32] x [0.016,0.109];
  3. t = x - xbar(gamma) satisfies |t| < d = 0.0016 (so t is in int I and clip_I is the identity);
  4. u = r - rbar(gamma) + eta(t, gamma) satisfies |u| < e = 0.00032.
Items 3 and 4 say that the point lies in the interior of L_gamma = Phi_gamma^{-1}([-d,d] x [-e,e]).
The chart coefficients are those of Table 1 of the main text (d4.py, variable coef); each is
widened by 1e-15 so that the decimal numbers of the table and their binary64 roundings in the
code are both covered.

Run from the code/ folder (about one second):
    python -B thm4_tangencies/checks/p1_in_L_check.py
The last line must start with PASS."""
import sys
from pathlib import Path
import numpy as np
from flint import arb, ctx

if not __debug__:
    raise RuntimeError('run without -O: the checks are assertions')
ctx.prec = 106
root = Path(__file__).resolve().parents[1]
data = np.load(root / 'snapshot/snapshot/logs/fold1.npz')
X0 = [float(v) for v in data['x'][0]]
g = float(data['g'])
assert data['x'].dtype == np.float64


def ball(c, r):
    """closed ball with exact binary64 centre c (or decimal string) and radius >= r"""
    return arb(c) + arb(0, r)


def poly(coeffs, z):
    y = arb(0)
    for a in coeffs[::-1]:
        y = y * z + ball(a, '1e-15')
    return y


COEF = dict(
    xbar=['0.2507425', '-0.0006493', '-0.0000267'],
    rbar=['0.04024655', '-0.0010749', '-0.0000474'],
    eta1=['0.54747', '-0.06766', '0.01353', '-0.00742', '0.00352'],
    eta2=['10.45', '-3.45', '1.55', '-0.55'],
    eta3=['24', '-6.5', '2.5'],
)
I_LO, I_HI, D_IN, E_IN = arb('-0.0045'), arb('0.023'), arb('0.0016'), arb('0.00032')

gamma = ball(g, '3e-14')
theta = ball(X0[0], '5e-11')
dtheta = ball(X0[1], '5e-11')
print('x_0   =', X0, ' g =', repr(g), '(%s)' % g.hex())

# 1. domain of the coordinates
assert theta > 0 and dtheta < 0
assert arb('0.0165') < gamma and gamma < arb('0.028')
s = (gamma / arb('0.018')).root(3)
shat = (s - arb('1.065')) / arb('0.095')
assert abs(shat) < 1
print('s     =', s, ' s_hat =', shat)

# 2. coordinates (x, r) of (2.3)
x = theta / s
r = (dtheta * dtheta / 2 + (theta - gamma).cos() - 1) / (theta * theta)
assert arb('0.19') < x and x < arb('0.32') and arb('0.016') < r and r < arb('0.109')
print('x     =', x)
print('r     =', r)

# 3., 4. chart coordinates (3.1), (4.1)
xbar, rbar, eta1, eta2, eta3 = [poly(COEF[k], shat) for k in ('xbar', 'rbar', 'eta1', 'eta2', 'eta3')]
t = x - xbar
assert I_LO < t and t < I_HI          # clip_I(t) = t
den = 1 + eta3 * t
assert den > 0
u = r - rbar + eta1 * t - eta2 * t * t / den
print('t     =', t)
print('u     =', u)
mt = (D_IN - abs(t)).lower()
mu = (E_IN - abs(u)).lower()
print('margin d - |t| >', mt, '   (d = 0.0016)')
print('margin e - |u| >', mu, '   (e = 0.00032)')
assert abs(t) < D_IN and abs(u) < E_IN
assert mt > 0 and mu > 0
print('PASS: the period-one orbit of (C1), n = 1, lies in int L_gamma for all gamma in cl(I_1)')
