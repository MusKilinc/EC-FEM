"""Run benchmark models without manuscript values hard-coded as results.
nseg = subdivisions of EACH geometry/load segment, not each full physical member.
"""
from pathlib import Path
from functools import lru_cache
import csv,time
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh,spsolve
from scipy.integrate import quad
from ecfem_r1 import rector,rotate,ec_matrices,hermite_matrices

E=200e9; rho=7850.; b=.2
OUT=Path(__file__).resolve().parents[1]/'results'; OUT.mkdir(exist_ok=True)
@lru_cache(maxsize=16384)
def matrices(L,h0,h1,method,nq):
    return rector(E,rho,L,b,h0,h1,nq,method)
def build(name):
    if name=='cantilever': return [(0,0),(5,0)],[(0,1,.4,.2)],[0],{1:(0,-10000,0)},1
    if name.startswith('portal'):
        pts=[(0,0),(0,3),(3,4),(6,3),(6,0)]
        edges=[(0,1,.25,.5),(1,2,.5,.25),(2,3,.25,.5),(4,3,.25,.5)]
        loads={}
        if name=='portal9':
            new=[edges[0],edges[3]]
            for i,j,h0,h1 in edges[1:3]:
                prev=i
                for k in (1,2):
                    t=k/3; idx=len(pts); pts.append(tuple((1-t)*np.array(pts[i])+t*np.array(pts[j])))
                    new.append((prev,idx,h0+(h1-h0)*(k-1)/3,h0+(h1-h0)*t)); loads[idx]=(0,-100000,0);prev=idx
                new.append((prev,j,h0+(h1-h0)*2/3,h1))
            edges=new
        return pts,edges,[0,4],loads,2
    pts=[(6*i,3.5*j) for j in range(6) for i in range(4)]
    edges=[]
    for j in range(5):
        for i in range(4):edges.append((4*j+i,4*(j+1)+i,.7-.3*j/5,.7-.3*(j+1)/5))
    for j in range(1,6):
        for i in range(3):
            l=4*j+i; r=l+1; il=len(pts); ir=il+1
            pts.extend([(6*i+1.2,3.5*j),(6*(i+1)-1.2,3.5*j)])
            edges.extend([(l,il,.7,.35),(il,ir,.35,.35),(ir,r,.35,.7)])
    return pts,edges,list(range(4)),{},None

def run(name,method,nseg,nq=24):
    pts,edges,fixed,loads,probe=build(name); pts=list(pts); base_n=len(pts)
    row=[];col=[];kval=[];mval=[]; t0=time.perf_counter()
    for a,c,h0,h1 in edges:
        p=np.array(pts[a]);d=np.array(pts[c])-p;L=np.linalg.norm(d);phi=np.arctan2(d[1],d[0]);prev=a
        for j in range(nseg):
            nxt=c if j==nseg-1 else len(pts)
            if nxt==len(pts):pts.append(p+d*((j+1)/nseg))
            K,M=matrices(float(L/nseg),h0+(h1-h0)*j/nseg,h0+(h1-h0)*(j+1)/nseg,method,nq)
            K,M=rotate(K,M,phi); ix=[prev*3+i for i in range(3)]+[nxt*3+i for i in range(3)]
            row.extend(np.repeat(ix,6));col.extend(np.tile(ix,6));kval.extend(K.ravel());mval.extend(M.ravel());prev=nxt
    nd=3*len(pts); K=coo_matrix((kval,(row,col)),shape=(nd,nd)).tocsr(); M=coo_matrix((mval,(row,col)),shape=(nd,nd)).tocsr()
    free=np.setdiff1d(np.arange(nd),[3*j+i for j in fixed for i in range(3)])
    # Bending-only cantilever, to mirror the manuscript's 4 DOF element.
    if name=='cantilever':free=free[free%3!=0]
    K=K[free,:][:,free]; M=M[free,:][:,free]; buildtime=time.perf_counter()-t0
    t1=time.perf_counter(); nm=min(6,len(free))
    if len(free)<=60:
        w,V=eigh(K.toarray(),M.toarray(),subset_by_index=[0,nm-1])
    else:w,V=eigsh(K,k=nm,M=M,sigma=0,which='LM')
    if np.any(w<=0):raise ValueError('non-positive eigenvalue')
    order=np.argsort(w); w=w[order];V=V[:,order]; freq=np.sqrt(w)/(2*np.pi)
    residual=max(np.linalg.norm(K@V[:,i]-w[i]*(M@V[:,i]))/(np.linalg.norm(K@V[:,i])+abs(w[i])*np.linalg.norm(M@V[:,i])) for i in range(nm))
    f=np.zeros(nd)
    for node,val in loads.items(): f[node*3:node*3+3]=val
    disp=None
    if loads:
        U=np.zeros(nd); U[free]=spsolve(K,f[free]);disp=U[3*probe+1]*1000
    solve_time=time.perf_counter()-t1
    return dict(case=name,method=method,subdivisions=nseg,gauss=nq,nodes=len(pts),elements=len(edges)*nseg,active_dofs=len(free),tip_or_apex_mm=disp,**{f'f{i+1}_hz':freq[i] if i<len(freq) else None for i in range(6)},max_eigen_residual=residual,build_s=buildtime,solve_s=solve_time)

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

if __name__=='__main__':
    rows=[]
    for name in ('cantilever','portal5','portal9','multistory'):
        plans=[('EC',n,24) for n in (1,2,4,8,16,32)]+[('step',n,8) for n in (1,2,4,8,16,32)]+[('smooth',n,8) for n in (1,2,4,8,16,32)]
        if name=='cantilever':plans += [('step',n,8) for n in (5,10,50,500)]+[('smooth',64,8)]
        for m,n,q in plans:
            matrices.cache_clear()
            result=run(name,m,n,q); rows.append(result)
            print(name,m,n,result['active_dofs'],result['tip_or_apex_mm'],result['f1_hz'],flush=True)
    write_csv(OUT/'convergence.csv',rows)
    # quadrature sensitivity for three taper ratios, separate from mesh refinement
    qrows=[]
    for ratio in (.9,.5,.2,.05):
        L=5;h0=.4;h1=h0*ratio;K0,M0=rector(E,rho,L,b,h0,h1,160,'EC')
        for q in (4,8,10,16,24,48,80):
            K,M=rector(E,rho,L,b,h0,h1,q,'EC')
            qrows.append(dict(tip_root_ratio=ratio,gauss=q,K_relative=np.linalg.norm(K-K0)/np.linalg.norm(K0),M_relative=np.linalg.norm(M-M0)/np.linalg.norm(M0)))
    write_csv(OUT/'quadrature.csv',qrows)
