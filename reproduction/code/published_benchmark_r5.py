"""Published analytical frequency benchmark (Banerjee & Ananthapuvirajah, 2019).
Six-significant-digit values from Tables 1-2 (accepted version).
Dimensionless E=I_h=rho=A_h=L=1; lambda=omega.
For n=1, A=(1-alpha*x), I=(1-alpha*x)^3; for n=2, powers 2 and 4.
K_EC+M_H isolates the flexural matrix choice in Karabalis & Beskos (1983),
not a reimplementation of their whole paper or frame/geometric stiffness.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy.linalg import eigh
import mpmath as mp
from ecfem_r1 import ec_matrices, hermite_matrices
ROOT=Path(__file__).resolve().parents[1]
# Columns: CF for alpha=.2,.5,.8; PP same; CC same.
# doi:10.1016/j.compstruc.2019.106106, Tables 1 and 2.
PUB={
1:np.array([[3.60827,3.82379,4.29249,8.84619,7.12153,4.91976,20.0782,16.3356,11.8417],
[20.6210,18.3173,15.7427,35.4452,28.9518,21.3445,55.3399,44.9806,32.4755],
[56.1923,47.2648,36.8846,79.7303,64.9788,47.4820,108.483,88.1382,63.5118],
[109.318,90.4505,68.1164,141.721,115.351,83.8216,179.324,145.665,104.867],
[180.163,148.002,109.594,221.420,180.089,130.436,267.875,217.572,156.554]]),
2:np.array([[3.85512,4.62515,6.19639,8.82458,6.95659,4.35267,20.0966,16.4790,12.3819],
[21.0567,19.5476,18.3855,35.4656,29.1103,21.9379,55.3650,45.1758,33.2179],
[56.6303,48.5789,39.8336,79.7624,65.2277,48.4030,108.510,88.3528,64.3401],
[109.763,91.8128,71.2418,141.759,115.647,84.9298,179.353,145.890,105.747],
[180.611,149.390,112.828,221.462,180.413,131.666,267.905,217.805,157.467]])}
METHODS=('EC','K_EC+M_H','Hermite','midpoint')
def get_blocks(n,alpha,x0,le,ng=48):
    A=lambda x:(1-alpha*(x0+x))**n
    I=lambda x:(1-alpha*(x0+x))**(n+2)
    K,M=ec_matrices(1.,1.,le,A,I,ng)
    Kh,Mh=hermite_matrices(1.,1.,le,A,I,ng)
    Km,Mm=hermite_matrices(1.,1.,le,A,I,ng,stepwise=True)
    ix=np.ix_([1,2,4,5],[1,2,4,5])
    return [(K[ix],M[ix]),(K[ix],Mh[ix]),(Kh[ix],Mh[ix]),(Km[ix],Mm[ix])]
def exact_k(n,alpha):
    # Independent stationary bending solution w''=(a+b*x)/EI(x).
    # Analytic moments from substitution y=1-alpha*x, evaluated in high precision.
    mp.mp.dps=60
    a=mp.mpf(str(alpha));r=1-a
    J=[]
    for k in range(3):
        j=mp.mpf(0)
        for l in range(k+1):
            e=l-n-2
            integ=-mp.log(r) if e==-1 else (1-r**(e+1))/(e+1)
            j+=(-1)**l*math.comb(k,l)*integ
        J.append(j/a**(k+1))
    H=mp.matrix([[J[0],J[1]],[J[1],J[2]]])
    B=mp.matrix([[J[0]-J[1],J[1]-J[2]],[J[0],J[1]]])
    G=mp.matrix([[-1,-1,1,0],[0,-1,0,1]])
    C=B**-1*G
    return np.array((C.T*H*C).tolist(),float)
def compute(n,alpha,N,ng=48):
    size=2*(N+1)
    Ks=np.zeros((4,size,size));Ms=Ks.copy()
    for j in range(N):
        s=slice(2*j,2*j+4)
        for k,(K,M) in enumerate(get_blocks(n,alpha,j/N,1/N,ng)):
            Ks[k,s,s]+=K;Ms[k,s,s]+=M
    return Ks,Ms
def eig(K,M,bc):
    fixed={'CF':[0,1],'PP':[0,len(K)-2],'CC':[0,1,len(K)-2,len(K)-1]}[bc]
    free=np.setdiff1d(np.arange(len(K)),fixed)
    if len(free)<5:return None,None
    K=K[np.ix_(free,free)];M=M[np.ix_(free,free)]
    d=1/np.sqrt(K.diagonal());K=d[:,None]*K*d;M=d[:,None]*M*d
    q,v=eigh(M,K,subset_by_index=(len(K)-5,len(K)-1))
    q=q[::-1];v=v[:,::-1]
    vals=1/q
    r=max(np.linalg.norm(K@v[:,i]-vals[i]*M@v[:,i])/(np.linalg.norm(K@v[:,i])+np.linalg.norm(vals[i]*M@v[:,i])) for i in range(5))
    return np.sqrt(vals),r
def main():
    rows=[];checks=[]
    for n in [1,2]:
        for ia,alpha in enumerate([.2,.5,.8]):
            blocks=get_blocks(n,alpha,0,1,96)
            K,M=blocks[0];refK=exact_k(n,alpha)
            checks.append(dict(n=n,alpha=alpha,analytic_K_rel=np.linalg.norm(K-refK)/np.linalg.norm(refK),EC_H_mass_rel=np.linalg.norm(M-blocks[1][1])/np.linalg.norm(M)))
            for N in [4,8,16,32,64]:
                Ks,Ms=compute(n,alpha,N)
                for ib,bc in enumerate(['CF','PP','CC']):
                    ref=PUB[n][:,3*ib+ia]
                    for m,K,M in zip(METHODS,Ks,Ms):
                        f,res=eig(K,M,bc)
                        if f is None:continue
                        for j in range(5):
                            rows.append(dict(n=n,alpha=alpha,tip_ratio=1-alpha,bc=bc,subdivisions=N,method=m,mode=j+1,reference_lambda=ref[j],calculated_lambda=f[j],error_percent=100*(f[j]/ref[j]-1),residual=res))
    out=pd.DataFrame(rows);check=pd.DataFrame(checks)
    out.to_csv(ROOT/'results/published_benchmark_r5.csv',index=False)
    check.to_csv(ROOT/'results/closed_form_stiffness_r5.csv',index=False)
    agg=out.groupby(['n','subdivisions','method']).agg(max_abs_pct=('error_percent',lambda x:abs(x).max()),median_abs_pct=('error_percent',lambda x:abs(x).median()),max_res=('residual','max')).reset_index()
    agg.to_csv(ROOT/'results/published_summary_r5.csv',index=False)
    print(check.to_string(index=False));print(agg.to_string(index=False))
    print('rows',len(out),'max K discrepancy',check.analytic_K_rel.max())
    assert check.analytic_K_rel.max()<1e-10
    assert out[(out.subdivisions==64)&(out.method=='EC')].error_percent.abs().max()<.01
    assert out[(out.subdivisions==64)&(out.method=='EC')].residual.max()<1e-6
    print('PASS')
if __name__=='__main__':main()
