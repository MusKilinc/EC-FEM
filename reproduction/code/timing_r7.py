"""Repeated, shuffled wall-time measurement for Table 3 and Fig. 4.
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/timing_r7.py [repeats]
Every configuration is timed once per round, in a new random order each round,
after one untimed warm-up round. Accuracy is recomputed against the p-reference.
"""
from pathlib import Path
import platform
import random
import sys
import numpy as np
import pandas as pd
import scipy
from mesh_r3 import solve_case

OUT = Path(__file__).resolve().parents[1] / 'results'
GRID = [1, 2, 4, 5, 8, 10, 16, 20, 32]
FINE = {'cantilever': [50, 100, 200], 'portal9': [50, 100, 200], 'multistory': [50]}


def cpu():
    try:
        return next(l.split(':')[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name'))
    except (OSError, StopIteration):
        return platform.processor()


def main(repeats=30):
    p = pd.read_csv(OUT / 'p_convergence.csv').sort_values('degree').groupby('case').tail(1).set_index('case')
    cols = [f'f{k}_hz' for k in range(1, 7)]
    cfg = [(c, m, n) for c in FINE for m in ('EC', 'smooth', 'classic')
           for n in GRID + (FINE[c] if m == 'classic' else [])]
    for k in cfg:
        solve_case(*k)
    random.seed(20261231)
    rows = []
    for rep in range(repeats):
        random.shuffle(cfg)
        for c, m, n in cfg:
            r = solve_case(c, m, n)
            err = 100 * np.abs(np.array([r[x] for x in cols]) / p.loc[c, cols].to_numpy(float) - 1)
            rows.append(dict(case=c, method=m, subdivisions=n, active_dofs=r['active_dofs'], repeat=rep + 1,
                             total_ms=1e3 * r['total_s'], matrix_ms=1e3 * r['matrix_s'], eigen_ms=1e3 * r['eigen_s'], assembly_with_matrix_ms=1e3 * r['assembly_with_matrix_s'], static_ms=1e3 * r['static_s'],
                             max_first6_error_percent=err.max(), residual=r['max_eigen_residual']))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "timing_trials_r7.csv", index=False)
    g = d.groupby(['case', 'method', 'subdivisions', 'active_dofs'])
    s = g.agg(median_ms=('total_ms', 'median'), q25_ms=('total_ms', lambda x: x.quantile(.25)),
              q75_ms=('total_ms', lambda x: x.quantile(.75)), matrix_ms=('matrix_ms', 'median'),
              eigen_ms=('eigen_ms', 'median'), error_percent=('max_first6_error_percent', 'median'),
              residual=('residual', 'max')).reset_index()
    s['repeats'] = repeats
    s.to_csv(OUT / 'timing_r7.csv', index=False)
    ok = s[(s.error_percent <= .1) & (s.residual <= 1e-6)].sort_values('active_dofs')
    t = ok.groupby(['case', 'method'], sort=False).head(1).sort_values(['case', 'method'])
    t.to_csv(OUT / 'accuracy_targets_r7.csv', index=False)
    print(t.to_string(index=False))
    env = (f'CPU {cpu()}\nPlatform {platform.platform()}\nPython {platform.python_version()}\nNumPy {np.__version__}\n'
           f'SciPy {scipy.__version__}\nPandas {pd.__version__}\nRepeats {repeats}; one numerical-library thread\n')
    (OUT / 'runtime_environment_r7.txt').write_text(env)
    print(env)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30)
