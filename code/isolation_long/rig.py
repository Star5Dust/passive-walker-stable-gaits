# -*- coding: utf-8 -*-
"""Rigorous C^0/C^1 enclosure of the stride map P (convention (b)) of the simplest walker.
Lohner-type doubleton propagation  y = c + C*xi + B*e  (state dim 5 = theta, omega, phi, psi, gamma;
parameter dim 3 = two phase-plane directions + gamma), variational part  dy/dxi in C + B*rho.
Arb ball arithmetic (python-flint); Taylor method of order NORD with step HSTEP, a-priori enclosure + Lagrange remainder.
Heel strike: first t>0 with h=phi-2theta=0 and h'>0 (convention (b)); verified along the whole set."""
import numpy as np
from flint import arb, arb_mat, arb_series, ctx
ctx.prec = 64
NORD = 10
HSTEP = 0.125
PIECES = 4
class Fail(Exception):
    pass

def field(th, om, ph, ps, g, V, one):
    a = th - g
    s = a.sin(); c = a.cos(); sp = ph.sin(); cp = ph.cos()
    k = om * om - c
    F = [om, s, ps, s + k * sp]
    dF = None
    if V is not None:
        dF = []
        kcp = k * cp; tw = 2 * om * sp; ssp = s * sp
        for j in range(5):
            a0, a1, a2, a3 = V[j]
            da = (a0 - one) if j == 4 else a0
            cs = c * da
            dF.append([a1, cs, a3, cs + ssp * da + tw * a1 + kcp * a2])
    return F, dF

ID = [[(1 if i == j else 0) for i in range(4)] for j in range(5)]   # column j (j=4: gamma) of d(y1..y4)/d(y1..y4,gamma)

def taylor(y, g, n, V0):
    """Taylor coefficients 0..n+1 of the solution through y (list of 4 arb) and, if V0 is given
    (5 columns of 4 arb), of the variational matrix with initial value V0."""
    ctx.cap = n + 2
    Y0 = [arb_series([v]) for v in y]; G = arb_series([g]); one = arb_series([1])
    Y = list(Y0)
    if V0 is not None:
        I0 = [[arb_series([V0[j][i]]) for i in range(4)] for j in range(5)]
        V = [list(c) for c in I0]
    else:
        V = None
    for _ in range(n + 1):
        F, dF = field(Y[0], Y[1], Y[2], Y[3], G, V, one)
        Y = [Y0[i] + F[i].integral() for i in range(4)]
        if V is not None:
            V = [[I0[j][i] + dF[j][i].integral() for i in range(4)] for j in range(5)]
    Yc = [[Y[i][k] for k in range(n + 2)] for i in range(4)]
    Vc = None
    if V is not None:
        Vc = [[[V[j][i][k] for k in range(n + 2)] for i in range(4)] for j in range(5)]
    return Yc, Vc

def flat_rhs(yf, g):
    V = [yf[4 + 4 * j:8 + 4 * j] for j in range(5)]
    F, dF = field(yf[0], yf[1], yf[2], yf[3], g, V, arb(1))
    out = list(F)
    for j in range(5):
        out += dF[j]
    return out

def apriori(yf, g, Hint):
    """Box Bx with  yf + Hint*f(Bx) inside Bx  (Hint = [0,h] or [-d,d]): encloses state and variational matrix."""
    d = len(yf)
    f0 = flat_rhs(yf, g)
    Bn = [yf[i] + Hint * f0[i] for i in range(d)]
    for _ in range(60):
        Bi = [b + arb(0, 0.1 * float(b.rad()) + 1e-25) for b in Bn]
        fB = flat_rhs(Bi, g)
        Bn = [yf[i] + Hint * fB[i] for i in range(d)]
        if all(Bi[i].contains(Bn[i]) for i in range(d)):
            return Bi
    raise Fail("apriori")

def peval(Cf, s, n):
    v = arb(0)
    for k in range(n, -1, -1):
        v = v * s + Cf[k]
    return v

def midm(M):
    return arb_mat(M.nrows(), M.ncols(), [arb(M[i, j].mid()) for i in range(M.nrows()) for j in range(M.ncols())])

def col(v):
    return arb_mat(len(v), 1, list(v))

IDF = [arb(v) for j in range(5) for v in ID[j]]

class Dset:
    """doubleton + variational enclosure"""
    def __init__(s, c, C, B, e, rho, Xi):
        s.c, s.C, s.B, s.e, s.rho, s.Xi = c, C, B, e, rho, Xi
    def hull(s):
        m = s.C * s.Xi + s.B * s.e
        return [s.c[i] + m[i, 0] for i in range(5)]

def init_set(c0, A, r, gam, rg):
    """x0 = c0 + A*(xi1,xi2), |xi_i|<=r_i ; gamma = gam + xi3, |xi3|<=rg.  A: 2x2 floats (columns = directions)."""
    thc, omc = arb(c0[0]), arb(c0[1])
    if not all(np.isfinite(v) and v >= 0 for v in (r[0], r[1], rg)):
        raise ValueError('invalid input radius')
    Xi = col([arb(0, r[0]), arb(0, r[1]), arb(0, rg)])
    At = arb_mat(3, 3, [arb(A[0][0]), arb(A[0][1]), 0, arb(A[1][0]), arb(A[1][1]), 0, 0, 0, 1])
    dx = At * Xi
    th = thc + dx[0, 0]; om = omc + dx[1, 0]
    def DE(t, w):
        return arb_mat(5, 3, [1, 0, 0, 0, 1, 0, 2, 0, 0, 2 * (2 * t).sin() * w, 1 - (2 * t).cos(), 0, 0, 0, 1])
    y4 = (1 - (2 * thc).cos()) * omc
    c = [thc, omc, 2 * thc, arb(y4.mid()), arb(gam)]
    V0 = DE(th, om) * At
    C = midm(DE(thc, omc) * At)
    rho = V0 - C
    e = rho * Xi
    e[3, 0] = e[3, 0] + (y4 - c[3])
    B = arb_mat(5, 5, [1 if i == j else 0 for i in range(5) for j in range(5)])
    return Dset(c, C, B, e, rho, Xi)

def step(S, h, check, state):
    """advance by thin time h. state = dict(rising=bool) for the strike-convention check."""
    X = S.hull(); g = X[4]
    hh = arb(h)
    Bx = apriori(X[:4] + IDF, g, arb(0).union(hh))
    cf, _ = taylor(S.c[:4], S.c[4], NORD, None)
    Xf, XV = taylor(X[:4], g, NORD, [[arb(v) for v in ID[j]] for j in range(5)])
    Rf, RV = taylor(Bx[:4], g, NORD, [Bx[4 + 4 * j:8 + 4 * j] for j in range(5)])
    hp = hh ** (NORD + 1)
    phic = [peval(cf[i], hh, NORD) + Rf[i][NORD + 1] * hp for i in range(4)] + [S.c[4]]
    J = arb_mat(5, 5)
    for i in range(4):
        for j in range(5):
            J[i, j] = peval(XV[j][i], hh, NORD) + RV[j][i][NORD + 1] * hp
    J[4, 4] = 1
    cn = [arb(v.mid()) for v in phic]
    z = col([phic[i] - cn[i] for i in range(5)])
    JC = J * S.C; Cn = midm(JC); dC = JC - Cn
    JB = J * S.B
    Mf = np.array([[float(JB[i, j].mid()) for j in range(5)] for i in range(5)])
    rad = np.array([float(S.e[j, 0].rad()) + float(abs(S.e[j, 0].mid())) + 1e-30 for j in range(5)])
    order = np.argsort(-np.linalg.norm(Mf, axis=0) * rad)
    Q, _ = np.linalg.qr(Mf[:, order])
    Bn = arb_mat(5, 5, [arb(float(Q[i, j])) for i in range(5) for j in range(5)])
    Bi = Bn.inv()
    BJB = Bi * JB
    en = Bi * (z + dC * S.Xi) + BJB * S.e
    rn = Bi * dC + BJB * S.rho
    Sn = Dset(cn, Cn, Bn, en, rn, S.Xi)
    if check:
        # convention (b): no zero of h with h'>=0 on this time step (except t=0 itself).
        def hval(s):
            sp_ = s ** (NORD + 1)
            v = [peval(Xf[i], s, NORD) + Rf[i][NORD + 1] * sp_ for i in range(4)]
            return v[2] - 2 * v[0], v[3] - 2 * v[1]
        for p in range(PIECES):
            a = hh * p / PIECES; b = hh * (p + 1) / PIECES
            hv, hd = hval(a.union(b))
            if state['rising'] and (hd > 0) is True:
                continue                       # h(0)=0 and h increasing: h>0 on (0,b]
            state['rising'] = False
            if (hv > 0) is True or (hv < 0) is True or (hd < 0) is True:
                continue
            if (hd > 0) is True:
                hb = hset(Sn) if p == PIECES - 1 else hval(b)[0]
                if (hb < 0) is True:
                    continue                   # increasing and still negative at the end of the piece
                ha = hset(S) if p == 0 else hval(a)[0]
                if (ha > 0) is True:
                    continue                   # increasing and already positive at the start
            raise Fail("strike-convention check t=%.3f hv=%s hd=%s" % (state.get('t', 0) + float(a.mid()), hv, hd))
    return Sn

GH = arb_mat(1, 5, [-2, 0, 1, 0, 0])

def hset(S):
    return (GH * col(S.c))[0, 0] + (GH * S.C * S.Xi)[0, 0] + (GH * S.B * S.e)[0, 0]

def stride(c0, A, r, gam, rg, Tc, d0, want_c1=True):
    """Rigorous enclosure of P on {c0 + A xi} x [gam-rg, gam+rg].
    Tc: approximate strike time of the centre, d0 > half-variation of the strike time over the set (floats, heuristics only).
    Returns pc (2 floats), M (2x3 arb_mat), err (2 arb): P(xi) in pc + M xi + err;  DP (2x3 arb_mat) enclosing dP/dxi; Tint."""
    if not (np.isfinite(d0) and d0 > 0):
        raise ValueError('invalid strike window')
    S = init_set(c0, A, r, gam, rg)
    st = dict(rising=True)
    t = 0.0
    Tend = Tc - d0
    if Tend < 0.5:
        raise Fail("short")
    while t + HSTEP <= Tend:
        st['t'] = t; S = step(S, HSTEP, True, st); t += HSTEP
    h1 = Tend - t
    if h1 > 0:
        st['t'] = t; S = step(S, h1, True, st)
    S = step(S, d0, False, st)
    # --- event: section h = phi - 2 theta = 0 crossed upwards within |sigma| < d0
    X = S.hull(); g = X[4]
    Hset = hset(S)
    W = apriori(X[:4] + IDF, g, arb(0, d0))
    fW, _ = field(W[0], W[1], W[2], W[3], g, None, arb(1))
    hdW = fW[2] - 2 * fW[0]
    if not (hdW > 0) is True:
        raise Fail("hdot sign")
    if not (abs(Hset) < d0 * hdW) is True:
        raise Fail("strike window")
    G = [fW[i] / hdW for i in range(4)] + [arb(0)]
    gc = [arb(v.mid()) for v in G]
    Pi = arb_mat(5, 5, [(1 if i == j else 0) - gc[i] * GH[0, j] for i in range(5) for j in range(5)])
    wc = Pi * col(S.c); Mw = Pi * S.C
    Ew = Pi * S.B * S.e - col([Hset * (G[i] - gc[i]) for i in range(5)])
    dw = Mw * S.Xi + Ew
    w = [wc[i, 0] + dw[i, 0] for i in range(5)]
    def Dr(t, om):
        return arb_mat(2, 5, [-1, 0, 0, 0, 0, -2 * (2 * t).sin() * om, (2 * t).cos(), 0, 0, 0])
    rc = [-wc[0, 0], (2 * wc[0, 0]).cos() * wc[1, 0]]
    pc = [float(v.mid()) for v in rc]
    Drc = Dr(wc[0, 0], wc[1, 0]); Drw = Dr(w[0], w[1])
    M = Drc * Mw
    e2 = Drc * Ew + (Drw - Drc) * dw
    err = [rc[i] - arb(pc[i]) + e2[i, 0] for i in range(2)]
    if not (w[0] < 0) is True:
        pass   # theta at strike is negative for every case of interest; not needed for convention (b)
    out = dict(pc=pc, M=M, err=err, T=arb(Tc, d0), w=w)
    if want_c1:
        WV = arb_mat(5, 5)
        for j in range(5):
            for i in range(4):
                WV[i, j] = W[4 + 4 * j + i]
        WV[4, 4] = 1
        Vp = S.C + S.B * S.rho
        u = WV * Vp
        fw, _ = field(w[0], w[1], w[2], w[3], w[4], None, arb(1))
        hdw = fw[2] - 2 * fw[0]
        if not (hdw > 0) is True:
            raise Fail("hdot sign 2")
        sx = GH * u
        dwm = arb_mat(5, 3)
        for i in range(5):
            for j in range(3):
                dwm[i, j] = u[i, j] - (fw[i] if i < 4 else arb(0)) * sx[0, j] / hdw
        out['DP'] = Drw * dwm
        out['sig'] = [-sx[0, j] / hdw for j in range(3)]      # d(strike time)/d xi
    return out
