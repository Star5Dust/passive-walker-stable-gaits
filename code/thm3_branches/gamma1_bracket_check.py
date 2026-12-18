"""Heel-strike rules (a) and (b) on the bracket G = [0.0150884379, 0.0150884381] around gamma_1: period-one gaits.

What is proved (ball arithmetic, python-flint; integrator and Krawczyk test of the first manuscript, unchanged):
  1. Krawczyk test: for every slope in G there is exactly one solution (theta0, theta0', T) of the period-one
     equations in the box X. This is the box of Theorem B of the first manuscript (same call, pd.check).
  2. The initial points of X lie in the interior of the rectangle R.
  3. Route 1 (does not use R093). For EVERY starting point of X and every slope in G, on consecutive closed time pieces:
     before T_lo-0.25 either h != 0, or theta>0 and h'<0, or the piece starts at t=0 and h'>0; on the remaining pieces
     theta<0 and h'>0. For the gaits h(T)=0, so T is the strike time under both rules.
  4. Route 2 (uses the event order (E2) of R093 on all of R). At the single time tau=1.82: theta>0 and h<0.
     Hence t1 < tau < t0 and theta(t1)>0, so the two step maps agree at every point of X, for every slope in G.
What is NOT proved here: anything about starting points outside X or slopes outside G. The period-two gaits born at
gamma_1 are covered by p1/strike_p1_output.txt (amplitudes 0..1e-4, slopes up to 0.01508871), not by this program.

Run from the project folder:  python -B checks/gamma1_bracket_check.py      (a few seconds)"""
import sys
sys.path.insert(0, 'paper1')
from flint import arb
import pd, pw_rig

GA, GB = "0.0150884379", "0.0150884381"
R, dq, det, _ = pd.check(GA, GB, [0.23716586359160488, -0.23192707642403593, 3.9124092124805214])
if not R['ok']:
    raise SystemExit('FAIL Krawczyk')
X = R['X']
G = arb(GA).union(arb(GB))
print('X =', [v.str(12) for v in X])

s = (G / arb('0.018')) ** (arb(1) / 3)
x = X[0] / s
r = (X[1] ** 2 / 2 + (X[0] - G).cos() - 1) / X[0] ** 2
print('(x,r) =', x.str(12), r.str(12))
if not (x > arb('0.19') and x < arb('0.32') and r > arb('0.016') and r < arb('0.109')):
    raise SystemExit('FAIL not in R')

if not (X[0] > 0 and X[1] < 0 and X[0].rad() < 1e-9 and X[1].rad() < 4e-9 and X[2].rad() < 1e-9):
    raise SystemExit('FAIL initial box')
_, steps = pw_rig.integrate(pw_rig.init_state(X[0], X[1], False), G, X[2], False, keep=True, hstep=arb(1) / 8)
cut = arb(X[2].lower()) - arb('0.25')
TAU = arb('1.82')
PIECES = 16
end = arb(0)          # right end of the part of [0,T] covered so far
count = {'h!=0': 0, 'theta>0,h\'<0': 0, 'start': 0, 'final': 0}
route2 = False
for st in steps:
    if not (st.t0 - end).contains(0):
        raise SystemExit('FAIL gap between steps')
    H = st.h if st.h.rad() == 0 else arb(st.h.upper())
    end = st.t0 + st.h
    for p in range(PIECES):
        u = (H * p / PIECES).union(H * (p + 1) / PIECES)
        t = st.t0 + u
        th, w, ph, v = (st.value(i, u) for i in range(4))
        h, dh = ph - 2 * th, v - 2 * w
        if arb(t.upper()) < cut:
            if h > 0 or h < 0:
                k = 'h!=0'
            elif th > 0 and dh < 0:
                k = 'theta>0,h\'<0'
            elif st.t0 == 0 and p == 0 and dh > 0:
                k = 'start'
            else:
                raise SystemExit('FAIL piece at t=%s' % t)
        elif th < 0 and dh > 0:
            k = 'final'
        else:
            raise SystemExit('FAIL final piece at t=%s' % t)
        count[k] += 1
    if st.t0 <= TAU and TAU <= st.t0 + arb(H.lower()):
        u = TAU - st.t0
        th, ph = st.value(0, u), st.value(2, u)
        h = ph - 2 * th
        print('tau = 1.82: theta =', th.str(8), ' h =', h.str(8))
        route2 = bool(th > arb('0.0202') and h < arb('-0.0123'))
if not end.overlaps(X[2]) or not end.upper() >= X[2].upper():
    raise SystemExit('FAIL [0,T] not covered')
print('route 1 pieces', count, ' covered up to', end.str(10))
if not route2:
    raise SystemExit('FAIL route 2')
print('PASS: on', GA, '..', GB, 'the two rules agree: route 2 on the whole projected initial box, route 1 for the period-one solutions (h(T)=0)')
