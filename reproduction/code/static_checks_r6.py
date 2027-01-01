"""Static comparison of EC with stepped (midpoint-prismatic) meshes, Section 4.7.
Geometries follow the 2017 thesis (record 476247), Figures 3.6-3.9. All values are
computed here; no commercial software is used. Run: python code/static_checks_r6.py
Units inside the solver follow the source figures; the output is in mm and mrad.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from ecfem_r1 import rector, gauss
from mesh_r3 import classic, model, solve_case
from verify_r2 import shapes

OUT = Path(__file__).resolve().parents[1] / 'results'
FT = 304.8
B = [1, 2, 4, 5]
MESH = (1, 2, 4, 5, 10, 20, 50, 100, 200)


def cantilever(method, n, load, L=5., b=.3, h0=.9, h1=.6, E=1e9, q=1000.):
    """Tip deflection (mm) and rotation (mrad); E in kgf/m2 and q in kgf/m."""
    le = L / n
    K = np.zeros((2 * n + 2, 2 * n + 2))
    f = np.zeros(2 * n + 2)
    for i in range(n):
        ha, hb = h0 + (h1 - h0) * i / n, h0 + (h1 - h0) * (i + 1) / n
        k = rector(E, 1., le, b, ha, hb, 24, 'EC')[0] if method == 'EC' else classic(E, 1., le, b, (ha + hb) / 2)[0]
        if load == 'consistent':
            t, w = gauss(40)
            fe = q * le * (w @ shapes(t, le, 3, 'EC', ha, hb)[1])  # E and width cancel
        else:
            fe = q * np.array([le / 2, le**2 / 12, le / 2, -le**2 / 12])
        s = slice(2 * i, 2 * i + 4)
        K[s, s] += k[np.ix_(B, B)]
        f[s] += fe
    u = np.linalg.solve(K[2:, 2:], f[2:])
    return u[-2] * 1e3, u[-1] * 1e3


def values(case, method, n):
    if case == 'cantilever_udl':
        v, r = cantilever(method, n, 'consistent' if method == 'EC' else 'prismatic')
        return {'tip deflection (mm)': v, 'tip rotation (mrad)': r}
    r = solve_case(case, 'EC' if method == 'EC' else 'classic', n, modal=False)
    if case == 'thesis_portal':
        return {'ridge deflection (mm)': abs(r['displacement']) * 1e3, 'corner displacement (mm)': abs(r['corner_x']) * 1e3,
                'corner rotation (mrad)': abs(r['corner_rot']) * 1e3}
    return {'deflection at haunch end (mm)': abs(r['displacement']) * FT, 'rotation at haunch end (mrad)': abs(r['rotation']) * 1e3}


def flexible(L, h0, h1, b, E, G):
    """Tapered element from the flexibility method; G=None omits shear (factor 5/6)."""
    t, w = leggauss(40)
    x = (t + 1) / 2 * L
    w = w / 2 * L
    h = h0 + (h1 - h0) * x / L
    H = np.stack([L - x, np.ones_like(x)], 1)
    F = np.zeros((3, 3))
    F[0, 0] = np.sum(w / (E * b * h))
    F[1:, 1:] = H.T @ (H * (w / (E * b * h**3 / 12))[:, None])
    if G:
        F[1, 1] += np.sum(w / (G * 5 / 6 * b * h))
    R = np.array([[-1, 0, 0, 1, 0, 0], [0, -1, -L, 0, 1, 0], [0, 0, -1, 0, 0, 1]], float)
    return R.T @ np.linalg.inv(F) @ R


def shear_effect(case, sub=40):
    """Percentage increase of the probe deflection when shear is included, nu=0.30."""
    out = []
    for shear in (False, True):
        pts, edges, fixed, loads, probe, E, _, b, q, _ = model(case)
        pts = [np.array(p, float) for p in pts]
        el = []
        for i, j, h0, h1 in edges:
            a, c, prev = pts[i], pts[j], i
            for k in range(sub):
                if k == sub - 1:
                    nxt = j
                else:
                    pts.append(a + (c - a) * (k + 1) / sub)
                    nxt = len(pts) - 1
                el.append((prev, nxt, h0 + (h1 - h0) * k / sub, h0 + (h1 - h0) * (k + 1) / sub))
                prev = nxt
        n = 3 * len(pts)
        K = np.zeros((n, n))
        f = np.zeros(n)
        for i, j, h0, h1 in el:
            d = pts[j] - pts[i]
            L = np.hypot(*d)
            c, s = d / L
            T = np.kron(np.eye(2), [[c, s, 0], [-s, c, 0], [0, 0, 1]])
            ix = [3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2]
            K[np.ix_(ix, ix)] += T.T @ flexible(L, h0, h1, b, E, E / 2.6 if shear else None) @ T
            f[ix] += q * np.array([0, L / 2, L**2 / 12, 0, L / 2, -L**2 / 12])
        for node, v in loads.items():
            f[3 * node:3 * node + 3] += v
        free = np.setdiff1d(np.arange(n), [3 * j + i for j in fixed for i in range(3)])
        u = np.zeros(n)
        u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
        out.append(u[3 * probe + 1])
    return 100 * (out[1] / out[0] - 1)


if __name__ == '__main__':
    rows = []
    for case in ('thesis_portal', 'thesis_haunch_point', 'thesis_haunch_mixed', 'cantilever_udl'):
        ec = values(case, 'EC', 1)
        for n in MESH:
            for k, v in values(case, 'midpoint', n).items():
                rows.append(dict(case=case, quantity=k, subdivisions=n, EC_one_element=ec[k], midpoint=v,
                                 difference_percent=100 * (v / ec[k] - 1)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / 'static_comparison_r6.csv', index=False)
    print(d.pivot_table(index=['case', 'quantity', 'EC_one_element'], columns='subdivisions', values='difference_percent',
                        sort=False).to_string(float_format=lambda x: f'{x:.6g}'))
    a, b = cantilever('EC', 1, 'consistent'), cantilever('EC', 1, 'prismatic')
    print('cantilever, one EC element: consistent load', a, 'prismatic loads', b, 'change %', [100 * (y / x - 1) for x, y in zip(a, b)])
    x = np.polynomial.legendre.leggauss(60)
    s = (x[0] + 1) * 2.5
    I = .3 * (.9 - .06 * s)**3 / 12
    print('analytical', 2.5 * np.sum(x[1] * 500 * (5 - s)**3 / (1e9 * I)) * 1e3, 2.5 * np.sum(x[1] * 500 * (5 - s)**2 / (1e9 * I)) * 1e3)
    sh = {c: shear_effect(c) for c in ('thesis_portal', 'thesis_haunch_point', 'thesis_haunch_mixed')}
    pd.Series(sh, name='shear_increase_percent').to_csv(OUT / 'static_shear_r6.csv')
    print('shear increase %', sh)
