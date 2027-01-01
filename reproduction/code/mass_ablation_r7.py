"""Independent axial/flexural mass replacement with the same EC stiffness."""
from pathlib import Path
import numpy as np
import pandas as pd
import mesh_r3, verify_r2
from hybrid_frames_r6 import gable
OUT = Path(__file__).resolve().parents[1] / 'results'
original = mesh_r3.rector
A = np.ix_([0,3],[0,3])
B = np.ix_([1,2,4,5],[1,2,4,5])
METHODS = ['EC','cubic_bend','linear_axial','hybrid','smooth']

def rector(E,rho,L,b,h0,h1,n,method):
    if method in ('EC','smooth'):
        return original(E,rho,L,b,h0,h1,n,method)
    K,M = original(E,rho,L,b,h0,h1,n,'EC')
    _,H = original(E,rho,L,b,h0,h1,n,'smooth')
    M = M.copy()
    if method in ('hybrid','cubic_bend'):
        M[B] = H[B]
    if method in ('hybrid','linear_axial'):
        M[A] = H[A]
    return K,M

def main():
    old_v,old_m = verify_r2.build,mesh_r3.build
    rows = []
    try:
        mesh_r3.rector = rector
        for case,ratio in [('portal9',r) for r in (1,.75,.5,.25,.1)]+[('multistory',None)]:
            builder = gable(.5*ratio) if ratio is not None else old_v
            verify_r2.build = mesh_r3.build = builder
            ref = verify_r2.solve_model(case,'p',p=24 if ratio is not None else 14)['freq']
            for n in (1,2,4,8):
                for method in METHODS:
                    r = mesh_r3.solve_case(case,method,n)
                    e = 100*(np.array([r[f'f{k}_hz'] for k in range(1,7)])/ref-1)
                    rows.append(dict(case=case,depth_ratio=ratio,subdivisions=n,method=method,
                        active_dofs=r['active_dofs'],**{f'f{k+1}_signed_error_percent':v for k,v in enumerate(e)},
                        max_first6_error_percent=np.abs(e).max(),residual=r['max_eigen_residual']))
    finally:
        mesh_r3.rector = original
        verify_r2.build,mesh_r3.build = old_v,old_m
    df=pd.DataFrame(rows)
    assert df.residual.max()<1e-6
    assert df[df.depth_ratio==1].groupby('subdivisions').max_first6_error_percent.agg(lambda v:v.max()-v.min()).max()<1e-7
    df.to_csv(OUT/'mass_ablation_r7.csv',index=False)
    print(df[df.subdivisions==4].pivot(index=['case','depth_ratio'],columns='method',values='max_first6_error_percent').to_string())
if __name__=='__main__':
    main()
