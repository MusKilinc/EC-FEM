"""Effect of the axial stiffness on the EC convergence order of the fundamental frequency in the frames (Section 5).
The axial stiffness of every element is multiplied by 1, 10 and 100, in the tested model and in the p-reference alike.
Run from the package folder, after run_benchmarks.py: python code/axial_order_r11.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import verify_r2

OUT = Path(__file__).resolve().parents[1] / 'results'
MESH = (1, 2, 4, 8, 16)
local = verify_r2.local


def scaled(factor):
    def f(*args):
        K, M, ia, ib = local(*args)
        K = K.copy()
        K[np.ix_(ia, ia)] *= factor
        return K, M, ia, ib
    return f


def main():
    rows = []
    for case in ('portal9', 'multistory'):
        for factor in (1, 10, 100):
            verify_r2.local = scaled(factor)
            ref = verify_r2.solve_model(case, 'p', p=14)['freq'][0]
            check = abs(verify_r2.solve_model(case, 'p', p=12)['freq'][0] / ref - 1)
            assert check < 1e-10, check
            for method in ('EC', 'smooth'):
                e = [100 * (verify_r2.solve_model(case, method, nsub=n)['freq'][0] / ref - 1) for n in MESH]
                for k, n in enumerate(MESH):
                    rows.append(dict(case=case, axial_factor=factor, method=method, subdivisions=n, ref_f1_hz=ref, f1_error_percent=e[k],
                                     order_from_previous=np.log2(abs(e[k - 1] / e[k])) if k else np.nan, p12_p14_rel=check))
    verify_r2.local = local
    d = pd.DataFrame(rows)
    d.to_csv(OUT / 'axial_order_r11.csv', index=False)
    print(d.pivot(index=['case', 'method', 'axial_factor'], columns='subdivisions', values='order_from_previous').round(2).to_string())


if __name__ == '__main__':
    main()
