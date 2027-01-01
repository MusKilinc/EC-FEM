"""Nonlinear area/inertia profiles: independently integrated Ritz reference."""
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh
from scipy.special import roots_legendre
from ecfem_r1 import ec_matrices,hermite_matrices
from shear_rotary_r4 import integrate_basis
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; E=200e9; rho=7850.; L=5.; h0=.4; b=.2; P=10000.
profiles={'quadratic':lambda t:1-.5*t*t,'symmetric_waist':lambda t:1-.5*np.sin(np.pi*t)**2}
def solve(profile,n,method,ng):
    step=L/n
    K=np.zeros((2*n+2,2*n+2));M=K.copy()
    for i in range(n):
        h=lambda x:h0*profile((x+step*i)/L)
        A=lambda x:b*h(x)
        I=lambda x:b*h(x)**3/12
        if method=='EC':ke,me=ec_matrices(E,rho,step,A,I,ng)
        else:ke,me=hermite_matrices(E,rho,step,A,I,ng,stepwise=method=='midpoint')
        ix=[1,2,4,5];sl=slice(2*i,2*i+4)
        K[sl,sl]+=ke[np.ix_(ix,ix)];M[sl,sl]+=me[np.ix_(ix,ix)]
    K=K[2:,2:];M=M[2:,2:]
    f=np.zeros(2*n);f[-2]=P
    u=np.linalg.solve(K,f);d=1/np.sqrt(K.diagonal())
    Ks=d[:,None]*K*d;Ms=d[:,None]*M*d
    inv=eigh(Ms,Ks,subset_by_index=(max(0,len(K)-6),len(K)-1),eigvals_only=True)
    return u[-2],np.sqrt(1/inv[::-1])/(2*np.pi)
def pref(profile,p):
    z,wt=roots_legendre(100);t=(z+1)/2;wt=wt/2
    h=h0*profile(t);A=b*h;I=b*h**3/12
    B,_,N=integrate_basis(p,t)
    K=B.T@((wt*E*I/L)[:,None]*B)
    M=N.T@((wt*rho*A*L**3)[:,None]*N)
    inv=eigh(M,K,subset_by_index=(len(K)-6,len(K)-1),eigvals_only=True)
    return np.sqrt(1/inv[::-1])/(2*np.pi)
def main():
    rows=[]
    for name,pro in profiles.items():
        f20=pref(pro,36);fr=pref(pro,44)
        st=P*quad(lambda x:(L-x)**2/(E*b*(h0*pro(x/L))**3/12),0,L,epsabs=1e-15)[0]
        diff=np.max(abs(f20/fr-1))
        print(name,'p36-p44',diff,'exact disp mm',st*1000,'f1',fr[0])
        assert diff<1e-6
        for n in [1,2,4,8,16,32]:
            for method in ['EC','Hermite','midpoint']:
                u,f=solve(pro,n,method,48);u2,f2=solve(pro,n,method,96)
                qdiff=max(abs(u/u2-1),np.max(abs(f/f2-1)))
                assert qdiff<1e-7
                if method=='EC':assert abs(u/st-1)<1e-7
                rows.append(dict(profile=name,method=method,subdivisions=n,active_dofs=2*n,
                    disp_mm=u*1000,ref_disp_mm=st*1000,static_error_percent=100*(u/st-1),
                    f1_hz=f[0],ref_f1_hz=fr[0],f1_error_percent=100*(f[0]/fr[0]-1),
                    max_first6_error_percent=(100*np.max(abs(f/fr-1)) if len(f)==6 else np.nan),p36_p44_max_rel=diff,q48_q96_max_rel=qdiff))
    df=pd.DataFrame(rows);df.to_csv(ROOT/'results/nonlinear_profiles_r4.csv',index=False)
    print(df[df.subdivisions.isin([1,8,16])].to_string(index=False));print('PASS')
if __name__=='__main__':main()
