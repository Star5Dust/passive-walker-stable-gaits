# Floating-point check of the example in Section SM2 of the supplementary material.
# NOT a proof: plain double precision, no error bounds.  Runs in a few seconds.
#   P_mu(x,y) = ( -x(mu+x), (1-x) y/(4(1+mu)) + x ),  mu in [1/2, 3].
# Only the x-coordinate is iterated: the map is a skew product with contracting fibres, so periodic points of P_mu
# correspond to periodic points of F_mu(x) = -x(mu+x), with multipliers (F^q)' and prod c(x_i,mu).
# Usage:  python -B checks/example/example_check.py  (from the distribution root)
import math, itertools, sys

MU_PLUS, MU_MINUS = 3.0, 0.5
K0, K1 = 3.0/4.0, 25.0/16.0
ALPHA = math.log(1/K0)/math.log(K1/K0)

def F(x, mu):  return -x*(mu + x)
def dF(x, mu): return -mu - 2*x
def cfib(x, mu): return (1 - x)/(4.0*(1 + mu))

def inv_branch(y, mu, s):
    # preimage of y on the branch I_s: s=1 left (increasing), s=0 right (decreasing)
    d = math.sqrt(mu*mu - 4*y)
    return (-mu - d)/2 if s == 1 else (-mu + d)/2

def necklaces(q):
    seen = set(); out = []
    for w in itertools.product((0, 1), repeat=q):
        if w in seen: continue
        rots = {w[i:] + w[:i] for i in range(q)}
        seen |= rots
        if len(rots) == q: out.append(min(rots))
    return out

def omega(c):
    q = len(c); om = [0]*q
    if 1 not in c: return om
    for i in range(q):
        if c[i] == 1:
            j = 0
            while c[(i + 1 + j) % q] == 0: j += 1
            om[i] = 1 if j % 2 == 0 else 0
    return om

def orbit_at_right_end(c):
    # x_0 by backward iteration along the itinerary; the other points also by backward iteration (stable)
    q = len(c); x = 0.3
    for _ in range(80):
        for i in reversed(range(q)):
            x = inv_branch(x, MU_PLUS, c[i])
    xs = [0.0]*q; xs[0] = x; y = x
    for i in reversed(range(1, q)):
        y = inv_branch(y, MU_PLUS, c[i]); xs[i] = y
    return xs

def newton(xs0, mu, q):
    x = xs0
    for _ in range(60):
        y = x; d = 1.0
        for _ in range(q):
            d *= dF(y, mu); y = F(y, mu)
        if abs(d - 1.0) < 1e-12: return None, None
        step = (y - x)/(d - 1.0)
        x -= step
        if abs(step) < 1e-14: break
    else:
        return None, None
    y = x; d = 1.0
    for _ in range(q):
        d *= dF(y, mu); y = F(y, mu)
    if abs(y - x) > 1e-9: return None, None
    return x, d

ok = True
print("alpha_* = %.6f  (kappa0=%.2f, kappa1=%.2f)" % (ALPHA, K0, K1))
print("\n[1] right end mu=3: coding, pattern rule, flip rule, determinant bounds, q<=13")
print("  q  ell(q)  N(q)   max inside |det|  max outside |det|")
for q in range(1, 14):
    ell = 0; N = 0; mi = 0.0; mo = 0.0
    for c in necklaces(q):
        xs = orbit_at_right_end(c)
        # itinerary and periodicity
        if abs(F(xs[-1], MU_PLUS) - xs[0]) > 1e-9: ok = False; print("  not periodic", c)
        if any((x < -1.5) != (s == 1) for x, s in zip(xs, c)): ok = False; print("  itinerary mismatch", c)
        pat = [1 if x <= -MU_PLUS else 0 for x in xs]
        if pat != omega(c): ok = False; print("  pattern mismatch", c, pat, omega(c))
        lam = 1.0
        for x in xs: lam *= dF(x, MU_PLUS)
        z = c.count(0)
        if (lam < -1) != (z % 2 == 1): ok = False; print("  flip rule mismatch", c, lam)
        if abs(lam) <= 1: ok = False; print("  not expanding", c)
        for x, o in zip(xs, pat):
            d = abs(dF(x, MU_PLUS))*cfib(x, MU_PLUS)
            if o: mo = max(mo, d)
            else: mi = max(mi, d)
        if z % 2 == 1:
            ell += 1
            m = sum(pat)
            if m < ALPHA*q and m < q: N += 1
    if mi > K0 or mo > K1: ok = False
    print(" %2d  %5d  %5d   %.4f            %.4f" % (q, ell, N, mi, mo))

print("\n[2] continuation to the left of all admissible flip orbits, q<=7 (Newton in x, adaptive step)")
print("  word      m   a(approx)    b(approx)    pattern const  max|det B|              trace-zero")
ok2 = True
for q in range(2, 8):
    for c in necklaces(q):
        if c.count(0) % 2 == 0: continue
        om = omega(c); m = sum(om)
        if not (m < ALPHA*q and m < q): continue
        xs = orbit_at_right_end(c); x = xs[0]; mu = MU_PLUS
        lam = 1.0
        for t in xs: lam *= dF(t, mu)
        b = None; a = None; const = True; maxdet = 0.0; tz = False; prev_tr = None
        h = 1e-3
        while mu > MU_MINUS and a is None:
            mu2 = mu - h
            x2, lam2 = newton(x, mu2, q)
            good = x2 is not None and abs(x2 - x) < 0.02 and abs(lam2 - lam) < max(0.05, 0.02*abs(lam))
            if good:
                orb = [x2]
                for _ in range(q - 1): orb.append(F(orb[-1], mu2))
                good = not any(abs(orb[i] - orb[0]) < 1e-8 for i in range(1, q))
            if not good:
                h /= 2
                if h < 1e-11: a = mu
                continue
            pat = [1 if t <= -mu2 else 0 for t in orb]
            if pat != om: const = False
            fib = 1.0
            for t in orb: fib *= cfib(t, mu2)
            det = lam2*fib; tr = lam2 + fib
            maxdet = max(maxdet, abs(det))
            if b is None and lam2 > -1: b = mu
            if prev_tr is not None and (prev_tr < 0) != (tr < 0): tz = True
            prev_tr = tr; x = x2; mu = mu2; lam = lam2
            if lam > 1 - 1e-3: a = mu
            h = min(h*1.5, 1e-3)
        bound = K0**(q - m)*K1**m
        good_row = const and maxdet <= bound + 1e-12 and a is not None and b is not None and MU_MINUS < a < b < MU_PLUS and tz
        if not good_row: ok2 = False
        print("  %-8s %2d   %.6f     %.6f     %-5s          %.2e (<= %.2e)  %s"
              % ("".join(map(str, c)), m, a if a else float('nan'), b if b else float('nan'), const, maxdet, bound, tz))
ok = ok and ok2

print("\n[3] left end mu=1/2: fixed points only (sign changes of F^n(x)-x on [-1.6,1.1], n<=12)")
ok3 = True
for n in range(1, 13):
    M = 200000; prev = None
    for i in range(M + 1):
        x = -1.6 + 2.7*i/M; y = x
        for _ in range(n):
            y = F(y, MU_MINUS)
            if abs(y) > 10: break
        g = y - x
        if prev is not None and (prev < 0) != (g < 0) and abs(g) < 1 and abs(prev) < 1:
            if abs(x) > 1e-3 and abs(x + 1.5) > 1e-3: ok3 = False; print("  n=%d: extra root near %.4f" % (n, x))
        prev = g
print("  only the fixed points x=0 and x=-3/2 found:", ok3)
ok = ok and ok3
print("\n[4] the saddle Q=(-(mu+1), y_Q): multipliers mu+2 and (mu+2)/(4(mu+1)), product > 1 for all mu in J")
for mu in (0.5, 1.0, 2.0, 3.0):
    print("  mu=%.1f: %.4f, %.4f, det %.4f" % (mu, mu + 2, (mu + 2)/(4*(mu + 1)), (mu + 2)**2/(4*(mu + 1))))
print("\n[5] sup of |det DP| over x in (-mu,1] (inside) and over [-(mu+1),-mu] (outside), grid in (x,mu)")
si = so = 0.0
for a in range(0, 251):
    mu = 0.5 + 2.5*a/250
    for b in range(0, 2001):
        x = -(mu + 1) + (mu + 2)*b/2000
        d = abs(dF(x, mu))*cfib(x, mu)
        if x > -mu: si = max(si, d)
        else: so = max(so, d)
print("  inside %.4f (<= %.4f), outside %.4f (<= %.4f)" % (si, K0, so, K1))
if si > K0 + 1e-12 or so > K1 + 1e-12: ok = False
print("\nALL CHECKS AS EXPECTED" if ok else "\nSOME CHECK FAILED")
sys.exit(0 if ok else 1)
