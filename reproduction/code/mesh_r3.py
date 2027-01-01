"""Solver for the cost and static comparisons, using the authors' closed-form prismatic element matrices (AST extraction),
consistent axial correction and sparse assembly. R2 EC and Hermite retained.
One syntax-independent model definition, same supports, and identical load segment breaks.
"""
import os,sys,time,csv
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh,spsolve
from scipy.integrate import quad
from legacy_audit_r3 import source_frame
from run_benchmarks import build,E,rho,b
from ecfem_r1 import rector,rotate,gauss
from verify_r2 import shapes
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results'
orig=source_frame()
def classic(E,rho,L,width,depth,lumped=False):
    A=width*depth; I=width*depth**3/12
    K=orig['calculate_beam_frame_stiffness_matrix'](E,A,I,L)
    M=orig['calculate_beam_frame_mass_matrix'](rho,A,L)
    if not lumped:M[np.ix_([0,3],[0,3])]=rho*A*L/6*np.array([[2.,1.],[1.,2.]])
    return K,M

def model(case):
    if case in ['cantilever','portal9','multistory','thesis_portal']:
        name='portal9' if case=='thesis_portal' else case
        pts,edges,fixed,loads,probe=build(name)
        return pts,edges,fixed,loads,probe,E,rho,.25 if case=='thesis_portal' else b,0.,case=='cantilever'
    if case=='thesis_cantilever':
        # kgf-m system as printed; mass not used, E=2e5 kgf/cm2, P=100 kgf.
        return [(0,0),(10,0)],[(0,1,1.,.5)],[0],{1:(0,-100,0)},1,2e9,1.,.5,0.,True
    if case in ['thesis_haunch_point','thesis_haunch_mixed']:
        # kip-ft system; split exactly at two loads and geometry breaks.
        xs=[0.,8.,10.,14.,30.,40.]
        h=[2.5,2.1,2.,2.,2.,2.5]
        return [(x,0) for x in xs],[(i,i+1,h[i],h[i+1]) for i in range(len(xs)-1)],[0,5],{1:(0,-1,0),3:(0,-1,0)},2,4176000.,1.,2.5, -1. if case.endswith('mixed') else 0.,True
    raise ValueError(case)

def solve_case(case,method,nseg,modal=True,nq=24):
    pts,edges,fixed,loads,probe,E0,rho0,width,q,bending=model(case)
    pts=list(pts); base=len(pts); el=len(edges)*nseg; 
    row=np.empty(el*36,int);col=row.copy();kval=np.empty(el*36);mval=kval.copy()
    t0=time.perf_counter();tm=0.; trow=0; fs=np.zeros(3*(base+len(edges)*(nseg-1)));cache={}
    for a,c,h0,h1 in edges:
        p=np.array(pts[a]);d=np.array(pts[c])-p;L=np.linalg.norm(d);phi=np.arctan2(d[1],d[0]);prev=a
        for j in range(nseg):
            nxt=c if j==nseg-1 else len(pts)
            if nxt==len(pts):pts.append(p+d*((j+1)/nseg))
            le=L/nseg;ha=h0+(h1-h0)*j/nseg;hb=h0+(h1-h0)*(j+1)/nseg
            start=time.perf_counter()
            # identical caching policy: reuse an exact repeated local element profile.
            key=(round(le,13),round(ha,13),round(hb,13),method)
            if key not in cache:
                if method.startswith('classic'):km=classic(E0,rho0,le,width,(ha+hb)/2,method=='classic_lumped')
                else:km=rector(E0,rho0,le,width,ha,hb,nq,method)
                cache[key]=km
            K,M=cache[key]
            tm+=time.perf_counter()-start
            K,M=rotate(K,M,phi)
            ix=np.array([prev*3+i for i in range(3)]+[nxt*3+i for i in range(3)])
            sl=slice(trow,trow+36);row[sl]=np.repeat(ix,6);col[sl]=np.tile(ix,6);kval[sl]=K.ravel();mval[sl]=M.ravel();trow+=36
            if q:
                if method=='EC':
                    # EC shape function reconstruction; constants E and width cancel.
                    tt,ww=gauss(40);_,N=shapes(tt,le,3,'EC',ha,hb)
                    fe=q*le*(ww@N)
                else:fe=q*np.array([le/2,le**2/12,le/2,-le**2/12])
                fs[ix[[1,2,4,5]]]+=fe
            prev=nxt
    nd=3*len(pts)
    K=coo_matrix((kval,(row,col)),shape=(nd,nd)).tocsr(); M=coo_matrix((mval,(row,col)),shape=(nd,nd)).tocsr()
    free=np.setdiff1d(np.arange(nd),[3*j+i for j in fixed for i in range(3)])
    if bending:free=free[free%3!=0]
    K=K[free,:][:,free];M=M[free,:][:,free]
    for node,val in loads.items():fs[node*3:node*3+3]+=val
    ta=time.perf_counter()-t0
    # diagonal scaling for fine meshes; same symmetric solver and tolerance.
    scale=1/np.sqrt(K.diagonal()); Ks=K.multiply(scale[:,None]).multiply(scale[None,:]).tocsr();Ms=M.multiply(scale[:,None]).multiply(scale[None,:]).tocsr()
    U=np.zeros(nd); ts=0.; te=0.; residual=np.nan;freq=np.full(6,np.nan)
    if loads or q:
        t1=time.perf_counter();U[free]=scale*spsolve(Ks,fs[free]*scale);ts=time.perf_counter()-t1
    if modal:
        t1=time.perf_counter();nm=min(6,len(free))
        if len(free)<=6: w,V=eigh(Ks.toarray(),Ms.toarray(),subset_by_index=[0,nm-1])
        else:w,V=eigsh(Ks,k=nm,M=Ms,sigma=0.,which='LM',tol=1e-10,v0=np.linspace(1,2,len(free)))
        te=time.perf_counter()-t1
        order=np.argsort(w);w=w[order];V=V[:,order]
        if min(w)<=0:raise ValueError('non-positive eigenvalue')
        V=scale[:,None]*V
        residual=max(np.linalg.norm(K@V[:,i]-w[i]*(M@V[:,i]))/(np.linalg.norm(K@V[:,i])+abs(w[i])*np.linalg.norm(M@V[:,i])) for i in range(nm))
        freq[:nm]=np.sqrt(w)/(2*np.pi)
    d=dict(case=case,method=method,subdivisions=nseg,elements=el,active_dofs=len(free),unique_profiles=len(cache),displacement=U[3*probe+1] if probe is not None else np.nan,rotation=U[3*probe+2] if probe is not None else np.nan,corner_x=U[3] if 'portal' in case else np.nan,corner_y=U[4] if 'portal' in case else np.nan,corner_rot=U[5] if 'portal' in case else np.nan,
    matrix_s=tm,assembly_with_matrix_s=ta,static_s=ts,eigen_s=te,total_s=time.perf_counter()-t0,max_eigen_residual=residual,**{f'f{i+1}_hz':freq[i] for i in range(6)})
    return d

def save(path,rows):
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
