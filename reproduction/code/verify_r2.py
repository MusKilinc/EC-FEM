"""Independent p-refined displacement Ritz/FE benchmark and common-field MAC.
Shares only benchmark geometry, material constants, and EC element matrices with R1.
The p-reference uses polynomial displacement bases and directly integrates energy.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.linalg import eigh, solve
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh, spsolve
from scipy.optimize import linear_sum_assignment
from scipy.integrate import quad
from numpy.polynomial.legendre import Legendre,leggauss
from functools import lru_cache
from run_benchmarks import build, E,rho,b
from ecfem_r1 import rector
OUT=Path(__file__).resolve().parents[1]/'results'

@lru_cache(None)
def gauss(n):
    t,w=leggauss(n); return (t+1)/2,w/2

def poly_basis(t,L,p):
    # p denotes maximum polynomial degree for both fields; p>=3
    t=np.asarray(t)
    Na=[1-t,t]; Da=[-np.ones_like(t)/L,np.ones_like(t)/L]
    Nb=[1-3*t*t+2*t**3,L*(t-2*t*t+t**3),3*t*t-2*t**3,L*(-t*t+t**3)]
    Db=[(-6+12*t)/L**2,(-4+6*t)/L,(6-12*t)/L**2,(-2+6*t)/L]
    a=t*(1-t); ap=1-2*t; app=-2
    for k in range(p-1):
        P=Legendre.basis(k); v=P(2*t-1); d=2*P.deriv()(2*t-1)
        Na.append(a*v);Da.append((ap*v+a*d)/L)
        if k<=p-4:
            dd=4*P.deriv(2)(2*t-1)
            Nb.append(a*a*v)
            Db.append((2*(ap*ap+a*app)*v+4*a*ap*d+a*a*dd)/L**2)
    return tuple(np.array(x).T for x in (Na,Da,Nb,Db))

def shapes(t,L,p,method,h0,h1):
    if method=='p':
        Na,_,Nb,_=poly_basis(t,L,p);return Na,Nb
    if method!='EC':
        Na,_,Nb,_=poly_basis(t,L,3)
        return Na[:,:2],Nb[:,:4]
    # Reconstruction of EC field through independent quadrature of its explicit integrals.
    q,w=gauss(48); x=L*q; wx=L*w; hs=h0+(h1-h0)*q
    H=np.column_stack([L-x,np.ones(len(x))])
    F=H.T@(H*(wx/(E*b*hs**3/12))[:,None])
    G=np.array([[-1.,-L,1.,0.],[0.,-1.,0.,1.]])
    s=L*t[:,None]*q; ds=L*t[:,None]*w
    hh=h0+(h1-h0)*s/L
    j=ds*(L*t[:,None]-s)/(E*b*hh**3/12)
    J=np.column_stack([np.sum(j*(L-s),axis=1),np.sum(j,axis=1)])
    Nb=np.column_stack([np.ones(len(t)),L*t,np.zeros(len(t)),np.zeros(len(t))])+J@solve(F,G,assume_a='pos')
    a=np.sum(ds/(E*b*hh),axis=1)/np.sum(wx/(E*b*hs))
    return np.column_stack([1-a,a]),Nb

def local(L,h0,h1,p,method,flex_only):
    if method=='p':
        t,w=gauss(max(24,p+5)); Na,Da,Nb,Db=poly_basis(t,L,p)
        h=h0+(h1-h0)*t; A=b*h; I=b*h**3/12
        ka=Da.T@(Da*(L*w*E*A)[:,None]); kb=Db.T@(Db*(L*w*E*I)[:,None])
        ma=Na.T@(Na*(L*w*rho*A)[:,None]); mb=Nb.T@(Nb*(L*w*rho*A)[:,None])
        # endpoints first, then axial and flexural bubbles
        ia=[0,3]+list(range(6,6+p-1));ib=[1,2,4,5]+list(range(6+p-1,6+p-1+p-3))
        n=6+2*p-4;K=np.zeros((n,n));M=K.copy()
        for inds,k,m in [(ia,ka,ma),(ib,kb,mb)]:K[np.ix_(inds,inds)]=k;M[np.ix_(inds,inds)]=m
    else:
        K,M=rector(E,rho,L,b,h0,h1,32,method);ia=[0,3];ib=[1,2,4,5]
    return K,M,ia,ib

def solve_model(name,method,nsub=1,p=3,h_ratio=None,slenderness=None,nm=6):
    pts,edges,fixed,loads,probe=build(name)
    if h_ratio is not None:
        # Parametric rectangular cantilever, fixed root depth or root slenderness L/h0.
        h0=5/slenderness if slenderness else .4
        edges=[(0,1,h0,h0*h_ratio)]
    pts=list(pts);segs=[]
    for i,j,h0,h1 in edges:
        xy=np.array(pts[i]);d=np.array(pts[j])-xy;prev=i
        for k in range(nsub):
            nxt=j if k==nsub-1 else len(pts)
            if nxt==len(pts):pts.append(tuple(xy+d*(k+1)/nsub))
            segs.append((prev,nxt,h0+(h1-h0)*k/nsub,h0+(h1-h0)*(k+1)/nsub))
            prev=nxt
    nextid=3*len(pts); row=[];col=[];ks=[];ms=[];meta=[];exclude=set()
    for i,j,h0,h1 in segs:
        dx=np.array(pts[j])-pts[i];L=np.linalg.norm(dx);c,s=dx/L
        K,M,ia,ib=local(L,h0,h1,p,method,name=='cantilever')
        n=len(K);ids=list(range(3*i,3*i+3))+list(range(3*j,3*j+3))+list(range(nextid,nextid+n-6));nextid+=n-6
        T=np.eye(n);T[:2,:2]=T[3:5,3:5]=[[c,s],[-s,c]]
        K=T.T@K@T;M=T.T@M@T
        if name=='cantilever':exclude.update(ids[k] for k in ia)
        row.extend(np.repeat(ids,n));col.extend(np.tile(ids,n));ks.extend(K.ravel());ms.extend(M.ravel())
        meta.append((ids,T,ia,ib,L,h0,h1))
    exclude.update(3*i+j for i in fixed for j in range(3))
    free=np.array([i for i in range(nextid) if i not in exclude])
    K=coo_matrix((ks,(row,col)),shape=(nextid,nextid)).tocsr()[free,:][:,free]
    M=coo_matrix((ms,(row,col)),shape=(nextid,nextid)).tocsr()[free,:][:,free]
    # Diagonal stiffness scaling; congruence preserves generalized eigenvalues.
    d=1/np.sqrt(K.diagonal());D=coo_matrix((d,(np.arange(len(d)),np.arange(len(d))))).tocsr()
    Kd=D@K@D;Md=D@M@D
    if len(free)<=90:
        lam,v=eigh(Kd.toarray(),Md.toarray(),subset_by_index=[0,min(nm,len(free))-1])
    else:
        lam,v=eigsh(Kd,k=nm,M=Md,sigma=0,which='LM',tol=1e-11,v0=np.linspace(1,2,len(free)))
    order=np.argsort(lam);lam=lam[order];v=d[:,None]*v[:,order]
    if np.any(lam<=0):raise RuntimeError('nonpositive eigenvalue')
    V=np.zeros((nextid,len(lam)));V[free]=v
    ff=np.zeros(nextid)
    for i,load in loads.items():ff[3*i:3*i+3]=load
    U=np.zeros(nextid);U[free]=spsolve(K,ff[free]) if loads else 0
    residual=max(np.linalg.norm(K@v[:,i]-lam[i]*M@v[:,i])/(np.linalg.norm(K@v[:,i])+np.linalg.norm(lam[i]*M@v[:,i])) for i in range(len(lam)))
    return dict(freq=np.sqrt(lam)/2/np.pi,V=V,meta=meta,dofs=len(free),disp=U[3*probe+1]*1000 if probe is not None and loads else np.nan,residual=residual,method=method,p=p,nsub=nsub)

def sampled(model,ncommon=8,nq=12):
    # Use identical Gauss points across original geometry segments, with true rho*A weights.
    nsub=model['nsub']; assert ncommon%nsub==0
    allv=[]
    q,w=gauss(nq);npart=ncommon//nsub
    for ids,T,ia,ib,L,h0,h1 in model['meta']:
        t=np.ravel((np.arange(npart)[:,None]+q)/npart)
        wt=np.tile(w/npart,npart)*L*rho*b*(h0+(h1-h0)*t)
        Na,Nb=shapes(t,L,model['p'],model['method'],h0,h1)
        X=T@model['V'][ids]
        # Both local translations; axes are constant for each geometry segment.
        a=Na@X[ia];v=Nb@X[ib]
        allv.append(np.stack([a,v],axis=1).reshape(-1,a.shape[1])*np.repeat(np.sqrt(wt),2)[:,None])
    return np.vstack(allv)

def mac(A,B):
    A=A/np.linalg.norm(A,axis=0);B=B/np.linalg.norm(B,axis=0)
    return (A.T@B)**2

def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)

if __name__=='__main__':
    conv=[];modes=[];sweep=[];all_mac=[]
    for name in ('cantilever','portal9','multistory'):
        refs={}
        for p in ((4,6,8,10,12,14,16,18,20) if name=="cantilever" else (4,6,8,10,12,14)):
            r=solve_model(name,'p',p=p)
            refs[p]=r
            conv.append(dict(case=name,degree=p,dofs=r['dofs'],disp_mm=r['disp'],residual=r['residual'],**{f'f{i+1}_hz':v for i,v in enumerate(r['freq'])}))
        ref=refs[max(refs)];B=sampled(ref)
        print(name,'degree',ref['p'],ref['dofs'],ref['freq'],ref['disp'],'previous degree maxrel',np.max(abs(refs[ref['p']-2]['freq']/ref['freq']-1)),flush=True)
        for method in ('EC','smooth','step'):
            for n in (1,2,4,8):
                r=solve_model(name,method,nsub=n);A=sampled(r);C=mac(A,B)
                ix,iy=linear_sum_assignment(-C)
                for ii in range(C.shape[0]):
                    for jj in range(C.shape[1]):
                        all_mac.append(dict(case=name,method=method,subdivisions=n,mode=ii+1,reference_mode=jj+1,MAC=C[ii,jj]))
                for i,j in zip(ix,iy):
                    modes.append(dict(case=name,method=method,subdivisions=n,dofs=r['dofs'],mode=i+1,reference_mode=j+1,freq_hz=r['freq'][i],ref_hz=ref['freq'][j],error_percent=100*(r['freq'][i]/ref['freq'][j]-1),MAC=C[i,j],match_status='high_MAC' if C[i,j]>=.9 else 'low_MAC_candidate',residual=r['residual']))
    for slender in (10,20,40):
        for ratio in (1,.75,.5,.25,.1):
            ref=solve_model('cantilever','p',p=18,h_ratio=ratio,slenderness=slender)
            check=solve_model('cantilever','p',p=14,h_ratio=ratio,slenderness=slender)
            B=sampled(ref)
            h0=5/slender; static_exact=-10000*1000*quad(lambda x:(5-x)**2/(E*b*(h0*(1+(ratio-1)*x/5))**3/12),0,5,epsabs=1e-16)[0]
            for method in ('EC','smooth','step'):
                for n in (1,2,4):
                    r=solve_model('cantilever',method,nsub=n,h_ratio=ratio,slenderness=slender)
                    C=mac(sampled(r),B)
                    sweep.append(dict(slenderness=slender,ratio=ratio,method=method,subdivisions=n,dofs=r['dofs'],ref_f1=ref['freq'][0],ref_p14_p18_f1_rel=abs(check['freq'][0]/ref['freq'][0]-1),f1=r['freq'][0],f1_error_percent=100*(r['freq'][0]/ref['freq'][0]-1),ref_disp_mm=static_exact,p_reference_disp_mm=ref['disp'],disp_mm=r['disp'],disp_error_percent=100*(r['disp']/static_exact-1),MAC1=C[0,0]))
    save('mac_all_pairs.csv',all_mac);save('p_convergence.csv',conv);save('modal_mac.csv',modes);save('taper_sweep.csv',sweep)
    print('Saved',len(conv),len(modes),len(sweep),'rows')
