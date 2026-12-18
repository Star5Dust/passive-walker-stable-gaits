# -*- coding: utf-8 -*-
"""Rigorous verification of the hypotheses (H0)-(H5) of the horseshoe theorem (see ../result.md) for the stride map P
of the simplest walker (strike convention (b)).  Interval arithmetic: python-flint (Arb); enclosures by rig.py.
usage: python verify.py SETS.json GAMMA RG MODE OUT.jsonl [--procs 12] [--sample K] [--nx0 a,b] [--ny0 a,b] [--maxdepth D] [--maxboxes B]
  MODE = sets : covering relations + cone conditions on N0, N1
  MODE = gap  : every point of the gap G is mapped above the top side of N0 (x_0(P z) > 1)
The h-sets are N_i = { zr_i + A_i (alpha,beta)^T : alpha in al_i, beta in be_i } in coordinates (theta, s = theta+omega);
all numbers in SETS.json (zr, A, al, be, m) are binary floating point numbers and are used as exact reals."""
import sys, json, time, math
import numpy as np
EPS = {'0': -1, '1': 1}          # orientation of P along the exit direction on N0, N1
# required lower bounds for the expansion rates (every box must reach them; otherwise it is bisected).
# cycle conditions:  u00>1, u11>1, u01*u10>1  and the same for s.
UMIN = {'00': 1.08, '01': 3.0, '10': 0.40, '11': 2.0}
SMIN = {'00': 1.5, '01': 4.0, '10': 1.05, '11': 1.3}

def load_sets(fn):
    S = json.load(open(fn))
    for k, h in S.items():
        for e in ('al', 'be'):
            lo, hi = h[e]
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError('invalid chart interval')
        if 'A' not in h:
            u, v = math.radians(h['U']), math.radians(h['V'])
            h['A'] = [[math.cos(u), math.cos(v)], [math.sin(u), math.sin(v)]]
    return S

G_ = {}
def init(sets, gam, rg):
    import rig, wk
    from flint import arb, arb_mat
    G_.update(sets=sets, gam=gam, rg=rg, rig=rig, wk=wk, arb=arb, arb_mat=arb_mat)
    L = arb_mat(2, 2, [1, 0, 1, 1])
    for k, h in sets.items():
        A = arb_mat(2, 2, [arb(h['A'][0][0]), arb(h['A'][0][1]), arb(h['A'][1][0]), arb(h['A'][1][1])])
        h['AiL'] = A.inv() * L                       # (alpha,beta) = Ai*(L p - zr)
        h['Aizr'] = A.inv() * arb_mat(2, 1, [arb(h['zr'][0]), arb(h['zr'][1])])
        h['am'] = (h['al'][0] + h['al'][1]) / 2; h['ah'] = (h['al'][1] - h['al'][0]) / 2
        h['bm'] = (h['be'][0] + h['be'][1]) / 2; h['bh'] = (h['be'][1] - h['be'][0]) / 2
        for n, e in (('a', 'al'), ('b', 'be')):      # exact chart (used in every decision)
            h['x' + n + 'm'] = (arb(h[e][0]) + arb(h[e][1])) / 2; h['x' + n + 'h'] = (arb(h[e][1]) - arb(h[e][0])) / 2
        h['xA'] = A; h['xzr'] = arb_mat(2, 1, [arb(h['zr'][0]), arb(h['zr'][1])])

def exact_links(i, c0, Ac, r, x1, x2, y1, y2):
    """rigorous: the exact chart box lies in the integrated parameter box; returns T = d xi/d(alpha,beta) and the xi_1 range of the faces"""
    arb, arb_mat = G_['arb'], G_['arb_mat']; h = G_['sets'][i]
    Li = arb_mat(2, 2, [1, 0, -1, 1])
    Aci = arb_mat(2, 2, [arb(Ac[0][0]), arb(Ac[0][1]), arb(Ac[1][0]), arb(Ac[1][1])]).inv()
    cc = arb_mat(2, 1, [arb(c0[0]), arb(c0[1])]); face = {}
    for x in (x1, x2):
        for y in (y1, y2):
            ab = arb_mat(2, 1, [h['xam'] + arb(x) * h['xah'], h['xbm'] + arb(y) * h['xbh']])
            u = Aci * (Li * (h['xzr'] + h['xA'] * ab) - cc)
            if not (abs(u[0, 0]) < arb(r[0]) and abs(u[1, 0]) < arb(r[1])): raise AssertionError('box not covered')
            face[x] = face[x].union(u[0, 0]) if x in face else u[0, 0]
    return Aci * Li * h['xA'], face

def geom(i, x1, x2, y1, y2):
    h = G_['sets'][i]; A = np.array(h['A'])
    xc, yc, rx, ry = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2, (y2 - y1) / 2
    if not all(math.isfinite(v) and v >= 0 for v in (rx, ry)):
        raise ValueError('invalid box half-width')
    zc = np.array(h['zr']) + A @ np.array([h['am'] + xc * h['ah'], h['bm'] + yc * h['bh']])
    c0 = (float(zc[0]), float(zc[1] - zc[0]))
    c1 = A[:, 0] * h['ah']; c2 = A[:, 1] * h['bh']
    Ac = [[float(c1[0]), float(c2[0])], [float(c1[1] - c1[0]), float(c2[1] - c2[0])]]
    return c0, Ac, rx, ry

def chart_forms(j, o, r):
    """affine enclosures (x0, gx, ex), (y0, gy, ey) of the chart-j coordinates of P on the box"""
    arb, arb_mat = G_['arb'], G_['arb_mat']
    h = G_['sets'][j]
    pc = arb_mat(2, 1, [arb(o['pc'][0]), arb(o['pc'][1])])
    c = h['AiL'] * pc - h['Aizr']; g = h['AiL'] * o['M']; e = h['AiL'] * arb_mat(2, 1, o['err'])
    fx = ((c[0, 0] - h['xam']) / h['xah'], [g[0, k] / h['xah'] for k in range(3)], e[0, 0] / h['xah'])
    fy = ((c[1, 0] - h['xbm']) / h['xbh'], [g[1, k] / h['xbh'] for k in range(3)], e[1, 0] / h['xbh'])
    return fx, fy

def rng(f, xi):
    return f[0] + f[1][0] * xi[0] + f[1][1] * xi[1] + f[1][2] * xi[2] + f[2]

def lo(v): return float(v.lower())
def hi(v): return float(v.upper())

def work(task):
    mode, i, x1, x2, y1, y2 = task
    arb, arb_mat, rig, wk = G_['arb'], G_['arb_mat'], G_['rig'], G_['wk']
    gam, rg = G_['gam'], G_['rg']
    res = dict(task=task, ok=False)
    c0, Ac, rx, ry = geom(i, x1, x2, y1, y2)
    r = (rx * (1 + 1e-9) + 1e-13, ry * (1 + 1e-9) + 1e-13)
    Txi, faces = exact_links(i, c0, Ac, r, x1, x2, y1, y2)
    Acn = np.array(Ac); c0n = np.array(c0)
    okc, _, _, Tc, _ = wk.stride(c0n, gam, False)
    dTx = dTy = dTg = 0.0; bad = not okc
    if not bad:
        for sx, sy, sg in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0), (0, 0, 1), (0, 0, -1)):
            if sg != 0 and rg == 0: continue
            ok_, _, _, T_, _ = wk.stride(c0n + Acn @ np.array([sx * r[0], sy * r[1]]), gam + sg * rg, False)
            if not ok_: bad = True; break
            dT = abs(T_ - Tc)
            if sg: dTg = max(dTg, dT)
            elif sy == 0: dTx = max(dTx, dT)
            elif sx == 0: dTy = max(dTy, dT)
    res['split'] = 'x' if dTx >= dTy else 'y'
    if bad:
        res['why'] = 'float stride failed'; return res
    d0 = 1.25 * (dTx + dTy + dTg) + 1e-5
    o = None
    for att in range(3):
        try:
            o = rig.stride(c0, Ac, r, gam, rg, Tc, d0, want_c1=(mode == 'sets')); break
        except rig.Fail as e:
            res['why'] = str(e)[:60]; d0 *= 1.6
        except Exception as e:
            res['why'] = 'exc ' + repr(e)[:60]; break
    if o is None: return res
    xi = [arb(0, r[0]), arb(0, r[1]), arb(0, rg)]
    if mode == 'gap':
        fx, fy = chart_forms('0', o, r)
        X = rng(fx, xi)
        if (X > 1) is True:
            res['ok'] = True; res['gapmargin'] = lo(X) - 1
        else:
            res['why'] = 'gap image not above'
        return res
    hi_ = G_['sets'][i]; mi = arb(hi_['m']); out = {}
    # det DP = -cos(2 theta_T) * (1 + grad T . f_st(x)),  f_st = (omega, sin(theta-gamma))  (stance flow is area preserving
    # and decoupled from the swing leg; see result.md).  grad T . f_st = (dT/dxi) . (Ac^{-1} f_st).
    th0 = arb(c0[0]) + arb(Ac[0][0]) * xi[0] + arb(Ac[0][1]) * xi[1]; om0 = arb(c0[1]) + arb(Ac[1][0]) * xi[0] + arb(Ac[1][1]) * xi[1]
    cc = arb_mat(2, 2, [arb(Ac[0][0]), arb(Ac[0][1]), arb(Ac[1][0]), arb(Ac[1][1])]).inv() * arb_mat(2, 1, [om0, (th0 - arb(gam, rg)).sin()])
    c2T = (2 * o['w'][0]).cos()
    detP = -c2T * (1 + o['sig'][0] * cc[0, 0] + o['sig'][1] * cc[1, 0])
    Ai_ = np.array(hi_['A'])
    detAi = arb(hi_['A'][0][0]) * arb(hi_['A'][1][1]) - arb(hi_['A'][0][1]) * arb(hi_['A'][1][0])
    for j in ('0', '1'):
        hj = G_['sets'][j]; mj = arb(hj['m'])
        fx, fy = chart_forms(j, o, r)
        X = rng(fx, xi); Y = rng(fy, xi); q = {}
        if (X > 1) is True: q['cls'] = 'hi'
        elif (X < -1) is True: q['cls'] = 'lo'
        elif (abs(Y) < 1) is True:
            q['cls'] = 'in'; q['ycov'] = 1 - hi(abs(Y)); q['y'] = (lo(Y), hi(Y))
            D = hj['AiL'] * arb_mat(2, 2, [o['DP'][0, 0], o['DP'][0, 1], o['DP'][1, 0], o['DP'][1, 1]]) * Txi
            a, b, c, d = D[0, 0], D[0, 1], D[1, 0], D[1, 1]
            if not ((Y < 0) is True if i == '0' else (Y > 0) is True):      # (H5), same sign rule for both targets
                res['why'] = 'H5 sep'; return res
            if not ((a * EPS[i] > 0) is True):
                res['why'] = 'sign a'; return res
            e1 = abs(a) - mi * abs(b)
            sl = mj * e1 - abs(c) - mi * abs(d)
            detAj = arb(hj['A'][0][0]) * arb(hj['A'][1][1]) - arb(hj['A'][0][1]) * arb(hj['A'][1][0])
            det = detP * detAi / detAj          # determinant of d(alpha_j,beta_j)/d(alpha_i,beta_i)
            e3n = abs(a) - abs(c) / mj
            if not ((sl > 0) is True and (e1 > 0) is True and (e3n > 0) is True):
                res['why'] = 'cone'; return res
            if not ((c2T > 0) is True and (det > 0) is True):
                res['why'] = 'det'; return res
            e3 = e3n / abs(det)
            if not ((e1 > UMIN[i + j]) is True and (e3 > SMIN[i + j]) is True):
                res['why'] = 'rate'; return res
            q.update(e1=lo(e1), slack=lo(sl / (mj * abs(a))), e3=lo(e3), detlo=lo(abs(det)), dethi=hi(abs(det)), sdet=(1 if (det > 0) is True else -1))
        else:
            res['why'] = 'cover'; return res
        # exit sides: x=-1 must go to eps*X < -1, x=+1 to eps*X > 1
        for side, xs in ((-1, x1), (1, x2)):
            if xs == side:
                face = [faces[xs], xi[1], xi[2]]
                Xf = rng(fx, face) * EPS[i] * side
                if not ((Xf > 1) is True):
                    res['why'] = 'side'; return res
                q['side%+d' % side] = lo(Xf) - 1
        out[j] = q
    res['ok'] = True; res['out'] = out
    return res

def split(task, how, depth):
    mode, i, x1, x2, y1, y2 = task
    if how == 'x':
        xm = (x1 + x2) / 2; return [(mode, i, x1, xm, y1, y2), (mode, i, xm, x2, y1, y2)]
    ym = (y1 + y2) / 2; return [(mode, i, x1, x2, y1, ym), (mode, i, x1, x2, ym, y2)]

def gap_region(sets):
    """quadrilateral G (corners in (theta,s)) between the top side of N1 (alpha=al1) and the bottom side of N0 (alpha=al0);
    returned in chart-1 coordinates together with a float predicate 'certainly outside G'."""
    def corner(h, a, b): return np.array(h['zr']) + np.array(h['A']) @ np.array([a, b])
    h0, h1 = sets['0'], sets['1']
    q = [corner(h1, h1['al'][1], h1['be'][0]), corner(h1, h1['al'][1], h1['be'][1]), corner(h0, h0['al'][0], h0['be'][1]), corner(h0, h0['al'][0], h0['be'][0])]
    return q

def main():
    from multiprocessing import Pool
    a = sys.argv
    sets = load_sets(a[1]); gam = float(a[2]); rg = float(a[3]); mode = a[4]; outfn = a[5]
    if not (math.isfinite(rg) and rg >= 0): raise ValueError('invalid gamma radius')
    opt = lambda k, d: (a[a.index(k) + 1] if k in a else d)
    procs = int(opt('--procs', 12)); sample = int(opt('--sample', 0)); maxdepth = int(opt('--maxdepth', 9)); maxboxes = int(opt('--maxboxes', 10**9))
    nx0 = [int(v) for v in opt('--nx0', '256,384').split(',')]; ny0 = [int(v) for v in opt('--ny0', '32,32').split(',')]
    tasks = []
    if mode == 'sets':
        for n, i in enumerate(('0', '1')):
            for kx in range(nx0[n]):
                for ky in range(ny0[n]):
                    tasks.append(('sets', i, -1 + 2 * kx / nx0[n], -1 + 2 * (kx + 1) / nx0[n], -1 + 2 * ky / ny0[n], -1 + 2 * (ky + 1) / ny0[n]))
    else:
        from flint import arb, arb_mat
        import copy; gs = copy.deepcopy(sets); init(gs, gam, rg); h0, h1 = gs['0'], gs['1']   # sets itself stays picklable
        def chart(h, z):
            ab = h['xA'].inv() * (z - h['xzr']); return [(ab[0, 0] - h['xam']) / h['xah'], (ab[1, 0] - h['xbm']) / h['xbh']]
        def corner(h, x, y): return h['xzr'] + h['xA'] * arb_mat(2, 1, [h['xam'] + x * h['xah'], h['xbm'] + y * h['xbh']])
        Q = [[arb(1), arb(-1)], [arb(1), arb(1)], chart(h1, corner(h0, -1, 1)), chart(h1, corner(h0, -1, -1))]   # G in chart 1
        def cr(a_, b_, c_): return (b_[0] - a_[0]) * (c_[1] - a_[1]) - (b_[1] - a_[1]) * (c_[0] - a_[0])
        cv = [cr(Q[e], Q[(e + 1) % 4], Q[(e + 2) % 4]) for e in range(4)]
        sg = 1 if cv[0] > 0 else -1
        assert all(sg * v > 0 for v in cv), 'G not convex'
        n1 = [chart(h0, corner(h1, x, y))[0] for x in (-1, 1) for y in (-1, 1)]
        assert all(v < -1 for v in n1), 'N1 not below N0'          # so N1, G (and R) lie in {x0<=1}, N1 disjoint from N0
        print('convexity', cv, 'x0 of N1 corners', n1)
        fl = np.array([[float(v) for v in z] for z in Q])
        xmax = math.ceil(fl[:, 0].max() * 16 + 1e-9) / 16; ymin = math.floor(fl[:, 1].min() * 16 - 1e-9) / 16; ymax = math.ceil(fl[:, 1].max() * 16 + 1e-9) / 16
        assert all(z[0] >= 1 and z[0] <= xmax and z[1] >= ymin and z[1] <= ymax for z in Q), 'bounding box'
        def outside(t):
            cs = [[arb(x), arb(y)] for x in t[2:4] for y in t[4:6]]
            return any(all(sg * cr(Q[e], Q[(e + 1) % 4], c_) < 0 for c_ in cs) for e in range(4))
        G_['outside'] = outside
        nx, ny = nx0[0], ny0[0]
        for kx in range(nx):
            for ky in range(ny):
                X_ = lambda k: xmax if k == nx else 1 + (xmax - 1) * k / nx
                Y_ = lambda k: ymax if k == ny else ymin + (ymax - ymin) * k / ny
                t = ('gap', '1', X_(kx), X_(kx + 1), Y_(ky), Y_(ky + 1))
                if not outside(t): tasks.append(t)
    if sample: tasks = tasks[::sample]
    t0 = time.time(); leaves = []; unresolved = []; depth = 0; nwork = 0
    fout = open(outfn, 'w')
    with Pool(procs, initializer=init, initargs=(sets, gam, rg)) as pool:
        while tasks and depth <= maxdepth:
            nxt = []; nfail = 0; why = {}
            for res in pool.imap_unordered(work, tasks, chunksize=4):
                nwork += 1
                if res['ok']:
                    leaves.append(res); fout.write(json.dumps(res) + '\n')
                else:
                    nfail += 1; why[res.get('why', '?')[:24]] = why.get(res.get('why', '?')[:24], 0) + 1
                    if sample: unresolved.append(res); continue
                    for t in split(res['task'], res.get('split', 'x'), depth):
                        if mode == 'gap' and G_['outside'](t): continue
                        nxt.append(t)
            print('depth %d: boxes %d, failed %d  %s  [%.0fs]' % (depth, len(tasks), nfail, why, time.time() - t0), flush=True)
            if depth == maxdepth or len(nxt) > maxboxes:
                unresolved += [dict(task=t) for t in nxt]; nxt = []
            tasks = nxt; depth += 1
    fout.close()
    summ = dict(gamma=gam, rg=rg, mode=mode, boxes_ok=len(leaves), evaluations=nwork, unresolved=len(unresolved), seconds=time.time() - t0, sample=sample)
    if mode == 'gap':
        summ['gap_min_margin'] = min(r['gapmargin'] for r in leaves) if leaves else None
    else:
        for i in ('0', '1'):
            for j in ('0', '1'):
                L = [r['out'][j] for r in leaves if r['task'][1] == i]
                I = [q for q in L if q['cls'] == 'in']
                key = i + '->' + j
                if not I: continue
                summ[key] = dict(n_in=len(I), n_lo=sum(q['cls'] == 'lo' for q in L), n_hi=sum(q['cls'] == 'hi' for q in L),
                                 ycov=min(q['ycov'] for q in I), yrange=[min(q['y'][0] for q in I), max(q['y'][1] for q in I)],
                                 urate=min(q['e1'] for q in I), srate=min(q['e3'] for q in I), cone_slack=min(q['slack'] for q in I),
                                 absdet=[min(q['detlo'] for q in I), max(q['dethi'] for q in I)], sdet=sorted(set(q['sdet'] for q in I)),
                                 side_minus=min([q['side-1'] for q in L if 'side-1' in q], default=None), side_plus=min([q['side+1'] for q in L if 'side+1' in q], default=None))
        try:
            u = lambda k: summ[k]['urate']; s = lambda k: summ[k]['srate']
            summ['cycles_u'] = {'0': u('0->0'), '1': u('1->1'), '01': u('0->1') * u('1->0')}
            summ['cycles_s'] = {'0': s('0->0'), '1': s('1->1'), '01': s('0->1') * s('1->0')}
            summ['ysep'] = {j: [summ['0->' + j]['yrange'], summ['1->' + j]['yrange']] for j in ('0', '1')}
        except Exception as e:
            summ['note'] = repr(e)
    from flint import arb as A_
    want = opt('--cover', None)
    if want: assert all(abs(A_(v) - A_(gam)) < A_(rg) for v in want.split(',')), 'gamma endpoints'
    cyc = all(v > 1 for k in ('cycles_u', 'cycles_s') for v in summ[k].values()) if mode == 'sets' else summ['gap_min_margin'] > 0
    summ['ALL_VERIFIED'] = bool(len(unresolved) == 0 and not sample and cyc)
    print(json.dumps(summ, indent=1))
    json.dump(summ, open(outfn.replace('.jsonl', '_summary.json'), 'w'), indent=1)

if __name__ == '__main__':
    main()
