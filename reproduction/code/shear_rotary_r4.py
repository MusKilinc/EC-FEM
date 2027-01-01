"""Independent global Ritz model for rectangular tapered cantilevers.
t=x/L; w=L*u. Rotation phi and shear gamma independent polynomial fields:
phi=integral(P), u=integral(phi)+integral(gamma), with u(0)=phi(0)=0.
Thus gamma=u'-phi exactly, avoids shear locking from inconsistent spaces.
No EC shape functions or assembly reused.
"""
from pathlib import Path
import numpy as np
from numpy.polynomial import Legendre
from scipy.linalg import eigh, block_diag
from scipy.special import roots_legendre
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
E=200e9; rho=7850.; nu=.3; kappa=5/6; G=E/(2*(1+nu)); L=5.; b=.2
def integrate_basis(p,t):
    po=[]; ph=[]; u=[]
    for j in range(p):
        a=Legendre.basis(j,domain=[0,1])*np.sqrt(2*j+1)
        q=a.integ(lbnd=0); r=q.integ(lbnd=0)
        po.append(a(t));ph.append(q(t));u.append(r(t))
    # P, integrated P, twice-integrated P
    return [np.array(x).T for x in [po,ph,u]]
def solve(s,ratio,p,ng=96):
    h0=L/s
    z,q=roots_legendre(ng);t=(z+1)/2;q=q/2
    h=h0*(1-(1-ratio)*t);A=b*h;I=b*h**3/12
    P,phi,U=integrate_basis(p,t)
    # p+1 gamma functions to span complete shear space; redundant high degree 
    # is not used: p gamma + one extra P_p and phi degree p.
    Pg,Ug,_=integrate_basis(p+1,t)
    def wgram(a,wt,c=None):
        return a.T @ ((q*wt)[:,None]*(a if c is None else c))
    Kb=wgram(P,E*I/L); Ks=wgram(Pg,kappa*G*A*L)
    K=block_diag(Kb,Ks)
    Meb=wgram(U,rho*A*L**3)
    Mr=wgram(phi,rho*I*L)
    Mfull=wgram(np.column_stack([U,Ug]),rho*A*L**3)
    Mfull[:p,:p]+=Mr
    def freq(K,M):
        d=1/np.sqrt(K.diagonal()); Ks=d[:,None]*K*d
        Ms=d[:,None]*M*d
        inv=eigh(Ms,Ks,subset_by_index=(len(K)-6,len(K)-1),eigvals_only=True,driver='gvx')
        v=1/inv[::-1]
        if np.any(v<=0):raise ValueError(v)
        return np.sqrt(v)/(2*np.pi)
    # separate numerical displacement and exact integral for static check
    _,pt,ut=integrate_basis(p,np.array([1.]))
    _,ugt,_=integrate_basis(p+1,np.array([1.]))
    F=L*np.r_[ut.ravel(),ugt.ravel()] # unit tip force
    static=F@np.linalg.solve(K,F); bend=L**3*np.sum(q*(1-t)**2/(E*I)); shear=L*np.sum(q/(kappa*G*A))
    return freq(Kb,Meb),freq(Kb,Meb+Mr),freq(K,Mfull),bend,shear,static
def main():
    rows=[]; checks=[]
    for s,ratio in [(s,r) for s in [10,12.5,20,40] for r in [1,.75,.5,.25,.1]]:
        lo=solve(s,ratio,20);hi=solve(s,ratio,28)
        conv=max(np.max(abs(a-b)/b) for a,b in zip(lo[:3],hi[:3]))
        stat_err=abs(hi[5]/(hi[3]+hi[4])-1)
        checks.append((s,ratio,conv,stat_err))
        for m,(eb,ray,ti) in enumerate(zip(*hi[:3]),1):
            rows.append(dict(slenderness=s,depth_ratio=ratio,mode=m,eb_hz=eb,rayleigh_hz=ray,timoshenko_hz=ti,
                rotary_reduction_percent=100*(eb-ray)/eb,total_reduction_percent=100*(eb-ti)/eb,
                shear_static_percent=100*hi[4]/hi[3],p20_p28_max_rel=conv,static_rel_error=stat_err))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'results/shear_rotary_r4.csv',index=False)
    beta=np.array([1.875104068711961,4.694091132974174,7.854757438237612,10.995540734875467,14.13716839104647,17.278759532088])
    ref=beta**2/(2*np.pi*L**2)*np.sqrt(E*(L/20)**2/(12*rho))
    check=df[(df.slenderness==20)&(df.depth_ratio==1)]
    e=np.max(abs(check.eb_hz.to_numpy()/ref-1))
    actual=df[(df.slenderness==12.5)&(df.depth_ratio==.5)]
    print('uniform analytical EB max rel error, first six',e)
    print('p20-28 max relative difference across models and first six',max(x[2] for x in checks))
    print('static analytical vs Ritz max relative error',max(x[3] for x in checks))
    print('R3 actual cantilever EB fundamental',actual.eb_hz.iloc[0], 'reference 14.188063')
    print(actual.to_string(index=False))
    assert e<1e-7
    assert max(x[2] for x in checks)<1e-4
    assert max(x[3] for x in checks)<1e-7
    assert abs(actual.eb_hz.iloc[0]/14.188063-1)<1e-6
    assert np.all(df.total_reduction_percent>=-1e-7)
    print('PASS')
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.9),layout='constrained')
    for s,lin in [(10,'-'),(20,'--'),(40,':')]:
        d=df[(df.slenderness==s)&(df.depth_ratio==.5)]
        axs[0].plot(d['mode'],d.total_reduction_percent,lin,marker='o',ms=4,label=f'L/h₀={s}')
        d=df[(df.slenderness==s)&(df['mode']==1)].sort_values('depth_ratio')
        axs[1].plot(d.depth_ratio,d.shear_static_percent,lin,marker='s',ms=4,label=f'L/h₀={s}')
    axs[0].set(xlabel='Ordered transverse frequency index',ylabel='Frequency reduction (%)',xticks=range(1,7),title='(a) Depth ratio 0.50')
    axs[1].set(xlabel='Tip/root depth ratio',ylabel='Shear / bending tip deflection (%)',title='(b) Static tip load')
    for a in axs:a.grid(alpha=.22);a.legend(fontsize=8)
    for ext in ['png','pdf']:fig.savefig(ROOT/f'results/shear_rotary_r4.{ext}',dpi=350)
if __name__=='__main__':main()
