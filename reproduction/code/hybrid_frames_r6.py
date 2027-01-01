"""Mass-interpolation control on the frame models.
Place in code/ of the reproducibility package and run: python code/hybrid_frames_r6.py

EC       : static-equilibrium stiffness and static-equilibrium mass
Hybrid   : static-equilibrium stiffness and cubic/linear mass (K_EC + M_H)
Hermite  : continuous-property cubic/linear stiffness and mass
Errors are relative to the independent p-refined model (degree 14 for the frames, 20 for the cantilever, 24 in Part 2).

Part 1: the three benchmark models of the paper.
Part 2: gable frame with the eaves depth fixed at 0.50 m and the thin-end depth varied.
Part 3: EC versus hybrid by boundary condition; needs results/published_benchmark_r5.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import mesh_r3
import verify_r2

OUT = Path(__file__).resolve().parents[1] / 'results'
_rector = mesh_r3.rector
_build = verify_r2.build
METHODS = ('EC', 'hybrid', 'smooth')


def rector(E, rho, L, b, h0, h1, n, method):
    if method == 'hybrid':
        K, _ = _rector(E, rho, L, b, h0, h1, n, 'EC')
        _, M = _rector(E, rho, L, b, h0, h1, n, 'smooth')
        return K, M
    return _rector(E, rho, L, b, h0, h1, n, method)


def errors(case, method, n, ref):
    r = mesh_r3.solve_case(case, method, n)
    f = np.array([r[f'f{k}_hz'] for k in range(1, 7)])
    e = 100 * (f / ref - 1)
    return r, e


def gable(thin):
    """portal9 geometry with thin-end depth `thin` instead of 0.25 m; eaves stay 0.50 m."""
    def build(name):
        pts, edges, fixed, loads, probe = _build(name)
        g = lambda h: .5 - (.5 - h) * (.5 - thin) / .25
        return pts, [(i, j, g(a), g(b)) for i, j, a, b in edges], fixed, loads, probe
    return build


def main():
    mesh_r3.rector = rector
    rows = []
    for case, p in (('cantilever', 20), ('portal9', 14), ('multistory', 14)):
        ref = verify_r2.solve_model(case, 'p', p=p)['freq']
        for n in (1, 2, 4, 8, 16):
            for m in METHODS:
                r, e = errors(case, m, n, ref)
                full = np.all(np.isfinite(e))
                rows.append(dict(case=case, method=m, subdivisions=n, active_dofs=r['active_dofs'],
                                 f1_error_percent=e[0], max_first6_error_percent=np.abs(e).max() if full else np.nan,
                                 residual=r['max_eigen_residual']))
    a = pd.DataFrame(rows)
    a.to_csv(OUT / 'hybrid_frames_r6.csv', index=False)

    rows = []
    for thin in (.5, .375, .25, .125, .05):
        b = gable(thin)
        verify_r2.build = b
        mesh_r3.build = b
        hi = verify_r2.solve_model('portal9', 'p', p=24)['freq']
        lo = verify_r2.solve_model('portal9', 'p', p=20)['freq']
        for n in (1, 2, 4, 8):
            for m in METHODS:
                r, e = errors('portal9', m, n, hi)
                rows.append(dict(depth_ratio=thin / .5, method=m, subdivisions=n, active_dofs=r['active_dofs'],
                                 f1_error_percent=e[0], max_first6_error_percent=np.abs(e).max(),
                                 p20_p24_max_rel=np.abs(lo / hi - 1).max(), residual=r['max_eigen_residual']))
    verify_r2.build = _build
    mesh_r3.build = _build
    mesh_r3.rector = _rector
    s = pd.DataFrame(rows)
    print(s.groupby('depth_ratio').p20_p24_max_rel.max().to_string())

    # Part 3: boundary-condition breakdown of the published-frequency benchmark
    q = pd.read_csv(OUT / 'published_benchmark_r5.csv')
    q['abs_error'] = q.error_percent.abs()
    w = q.pivot_table(index=['n', 'alpha', 'bc', 'mode', 'subdivisions'], columns='method', values='abs_error').reset_index()
    w['EC_better'] = w['EC'] < w['K_EC+M_H']
    w['ratio'] = w['K_EC+M_H'] / w['EC']
    g = w.groupby(['bc', 'subdivisions']).agg(EC_better=('EC_better', 'sum'), cases=('EC_better', 'size'),
                                              median_ratio=('ratio', 'median')).reset_index()
    g.to_csv(OUT / 'mass_choice_by_bc_r6.csv', index=False)
    print(g.to_string(index=False))
    print(w[w.alpha == .8].groupby(['bc', 'subdivisions']).ratio.median().unstack().to_string())
    s.to_csv(OUT / 'gable_taper_r6.csv', index=False)
    assert a.residual.max() < 1e-6 and s.residual.max() < 1e-6
    for d, k in ((a, ['case', 'subdivisions', 'active_dofs']), (s, ['depth_ratio', 'subdivisions', 'active_dofs'])):
        print(d.pivot_table(index=k, columns='method', values=['f1_error_percent', 'max_first6_error_percent'],
                            sort=False).to_string(float_format=lambda x: f'{x:.6f}'))
    print('reference p20-p24 max relative difference', s.p20_p24_max_rel.max())


if __name__ == '__main__':
    main()
