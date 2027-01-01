"""Read the exported node and segment files and check coarse EC models."""
import csv
from pathlib import Path
import numpy as np
import sympy as sp
from ecfem import VariableFrameElement, SystemAssembler

ROOT = Path(__file__).resolve().parents[1] / 'reproduction'


def rows(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def run(case):
    base = ROOT / 'benchmark_inputs'
    nodes = rows(base / f'{case}_nodes.csv')
    xy = np.array([[float(r['x_m']), float(r['y_m'])] for r in nodes])
    index = {r['node']: i for i, r in enumerate(nodes)}
    fixed = [3*i+k for i, r in enumerate(nodes)
             for k, key in enumerate(('fixed_x', 'fixed_y', 'fixed_rz'))
             if int(r[key]) or (case == 'cantilever' and k == 0)]
    force = np.array([float(r[key]) for r in nodes for key in ('Fx_N','Fy_N','Mz_Nm')])
    model = SystemAssembler(len(nodes))
    z = sp.Symbol('z')
    for r in rows(base / f'{case}_segments.csv'):
        i, j = index[r['start_node']], index[r['end_node']]
        dx, dy = xy[j] - xy[i]
        length = np.hypot(dx, dy)
        b, h0, h1 = [float(r[key]) for key in ('width_m','start_depth_m','end_depth_m')]
        h = h0 + (h1-h0)*z/length
        element = VariableFrameElement(float(r['E_Pa']), b*h**3/12, b*h, length, float(r['rho_kg_m3']))
        model.add_element(*element.get_global_matrices(np.arctan2(dy, dx)), i, j)
    K, M, free = model.get_reduced_system(fixed)
    reference = next(r for r in rows(ROOT/'results/convergence.csv')
                     if r['case']==case and r['method']=='EC' and r['subdivisions']=='1')
    count = min(6, len(free))
    freq, _ = model.solve_dynamic(K, M, count)
    np.testing.assert_allclose(freq, [float(reference[f'f{i+1}_hz']) for i in range(count)], rtol=1e-7)
    print(case, len(free), 'active DOFs, frequencies (Hz)', freq)
    if case != 'multistory':
        u = model.solve_static(K, force[free])
        probe = '2' if case == 'cantilever' else '3'
        mm = 1000*u[free.index(3*index[probe]+1)]
        np.testing.assert_allclose(mm, float(reference['tip_or_apex_mm']), rtol=1e-9)
        print('Vertical displacement (mm)', mm)
