# -*- coding: utf-8 -*-
"""
Second-order (jet) rigorous verifier for the period-1 gait of the simplest walking model.

Variables: x = (theta0, thetadot0) post-heelstrike state, T = step time, gamma = slope.
Integration of the state together with its first and second derivatives with respect to
(theta0, thetadot0, gamma) by an Arb Taylor method (a-priori enclosure + Lagrange remainder).

Outputs, as Jet1 objects in the 4 variables (theta0, thetadot0, gamma, T):
  G  = (-theta(T)-theta0, cos(2theta(T))thetadot(T)-thetadot0, phi(T)-2theta(T))
  the Jury quantities  q_plus = 1 - tr + det,  q_minus = 1 + tr + det,  q_det = 1 - det
of the 2x2 Poincare-map derivative DP (defined by the implicit-time formula at time T).
"""
import numpy as np
from flint import arb, arb_series, ctx
from jets import Jet2, Jet1

ctx.prec = 64
N = 12
HSTEP = arb(1) / 8
NV = 3                         # jet variables: theta0, thetadot0, gamma
M = 1 + NV + NV * (NV + 1) // 2  # entries per jet = 10
ZERO, ONE = arb(0), arb(1)


def f_jets(Y, gj):
    th, thd, ph, phd = Y
    a = th - gj
    s = a.sin(); c = a.cos(); sp = ph.sin()
    return [thd, s, phd, s + thd * thd * sp - c * sp]


def rhs_flat(Yf, gj, zero):
    Y = [Jet2.unflat(Yf[k * M:(k + 1) * M], NV) for k in range(4)]
    F = f_jets(Y, gj)
    out = []
    for J in F:
        out += J.flat()
    return out


def gamma_jet(g, zero, one):
    return Jet2.var(g, 2, NV, zero, one)


def taylor_coeffs(y, g, n):
    ctx.cap = n + 2
    zs = arb_series([0]); os_ = arb_series([1])
    gj = Jet2.var(arb_series([g]), 2, NV, zs, os_)
    d = len(y)
    Y = [arb_series([v]) for v in y]
    for _ in range(n + 1):
        F = rhs_flat(Y, gj, zs)
        Y = [arb_series([y[i]]) + F[i].integral() for i in range(d)]
    return [[Y[i][k] for k in range(n + 2)] for i in range(d)]


def rhs_point(y, g):
    gj = gamma_jet(g, ZERO, ONE)
    return rhs_flat(y, gj, ZERO)


def apriori(y, g, h):
    """Epsilon-inflation: B_{k+1} = inflate(y + [0,h] f(B_k)); stop when y + [0,h] f(B) is contained in B."""
    d = len(y)
    H = arb(0).union(h)
    f0 = rhs_point(y, g)
    Bn = [y[i] + H * f0[i] for i in range(d)]
    for _ in range(100):
        Bi = [b + arb(0, 0.1 * float(b.rad()) + 1e-30) for b in Bn]
        fB = rhs_point(Bi, g)
        Bn = [y[i] + H * fB[i] for i in range(d)]
        if all(Bi[i].contains(Bn[i]) for i in range(d)):
            return Bi
    raise RuntimeError("a-priori enclosure failed")


def peval(C, s, n):
    v = arb(0)
    for k in range(n, -1, -1):
        v = v * s + C[k]
    return v


class Step:
    __slots__ = ("t0", "h", "C", "R")

    def __init__(self, t0, h, C, R):
        self.t0, self.h, self.C, self.R = t0, h, C, R

    def val(self, i, s):
        return peval(self.C[i], s, N) + self.R[i][N + 1] * s ** (N + 1)


def integrate(y0, g, T, keep=False, hstep=HSTEP):
    y = list(y0)
    t = arb(0)
    steps = []
    Tlo = arb(T.lower())
    while True:
        if ((Tlo - t) > hstep) is True:
            h, last = hstep, False
        else:
            h, last = T - t, True
        B = apriori(y, g, h)
        C = taylor_coeffs(y, g, N)
        R = taylor_coeffs(B, g, N)
        ynew = [peval(C[i], h, N) + R[i][N + 1] * h ** (N + 1) for i in range(len(y))]
        if keep:
            steps.append(Step(t, h, C, R))
        if last:
            return ynew, steps
        y = ynew
        t = t + h


def init_jets(th0, thd0):
    a = Jet2.var(th0, 0, NV, ZERO, ONE)
    b = Jet2.var(thd0, 1, NV, ZERO, ONE)
    c2 = (2 * a).cos()
    Y = [a, b, 2 * a, (1 - c2) * b]
    out = []
    for J in Y:
        out += J.flat()
    return out


def evaluate(th0, thd0, g, T, keep=False):
    """Return dict with Jet1 objects (variables theta0, thetadot0, gamma, T) for G (3), q_plus,
    q_minus, q_det, and the integration steps (if keep)."""
    y0 = init_jets(th0, thd0)
    yT, steps = integrate(y0, g, T, keep)
    J = [Jet2.unflat(yT[k * M:(k + 1) * M], NV) for k in range(4)]
    gj = gamma_jet(g, ZERO, ONE)
    F = f_jets(J, gj)                 # d/dt of every jet component at time T
    # Jet1 in 4 variables (theta0, thetadot0, gamma, T)
    Y1 = [Jet1(J[k].v, [J[k].d[0], J[k].d[1], J[k].d[2], F[k].v]) for k in range(4)]
    # U[i][k] = d y_k / d x_i  (i = theta0, thetadot0, gamma)
    U = [[Jet1(J[k].d[i], [J[k].hess(i, 0), J[k].hess(i, 1), J[k].hess(i, 2), F[k].d[i]]) for k in range(4)]
         for i in range(3)]
    g1 = Jet1(g, [ZERO, ZERO, ONE, ZERO])
    th0j = Jet1(th0, [ONE, ZERO, ZERO, ZERO])
    thd0j = Jet1(thd0, [ZERO, ONE, ZERO, ZERO])
    f1 = f_jets(Y1, g1)
    th, thd, ph = Y1[0], Y1[1], Y1[2]
    c2 = (2 * th).cos(); s2 = (2 * th).sin()
    G = [-th - th0j, c2 * thd - thd0j, ph - 2 * th]
    dhf = f1[2] - 2 * f1[0]
    DP = [[None, None], [None, None]]
    for j in range(2):
        u = U[j]
        Tx = (u[2] - 2 * u[0]) / dhf
        w = [u[i] - f1[i] * Tx for i in range(4)]
        DP[0][j] = -w[0]
        DP[1][j] = -2 * s2 * thd * w[0] + c2 * w[1]
    tr = DP[0][0] + DP[1][1]
    det = DP[0][0] * DP[1][1] - DP[0][1] * DP[1][0]
    q = dict(q_plus=1 - tr + det, q_minus=1 + tr + det, q_det=1 - det)
    # Jacobian of G as Jet1 objects: DGj[i][p] = dG_i/dl_p, l = (theta0, thetadot0, gamma, T);
    # its gradient holds the second derivatives of G.
    cols = [U[0], U[1], U[2], f1]
    DGj = [[None] * 4 for _ in range(3)]
    for p in range(4):
        cp = cols[p]
        DGj[0][p] = -cp[0] - (ONE if p == 0 else ZERO)
        DGj[1][p] = -2 * s2 * thd * cp[0] + c2 * cp[1] - (ONE if p == 1 else ZERO)
        DGj[2][p] = cp[2] - 2 * cp[0]
    return dict(G=G, q=q, tr=tr, det=det, DP=DP, steps=steps, yT=Y1, dhf=dhf, DGj=DGj)


