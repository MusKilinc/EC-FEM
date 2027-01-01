"""Independent quadrature-based implementation of static EC shape functions.
Linear-elastic, straight, planar Euler--Bernoulli elements; positive EA and EI.
Local order [u1,v1,theta1,u2,v2,theta2]. No shear/rotary inertia.
"""
from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import solve

@lru_cache(None)
def gauss(n):
    x,w=leggauss(n)
    return (x+1)/2,w/2

def section_value(fun,x):
    y=np.broadcast_to(np.asarray(fun(x),dtype=float),np.shape(x))
    if not np.all(np.isfinite(y)) or np.any(y<=0):
        raise ValueError("Section must be positive and finite at sampled points")
    return y

def ec_matrices(E,rho,L,A,I,n=24):
    if min(E,rho,L)<=0: raise ValueError("Positive material and length required")
    t,w=gauss(n); x=L*t; wx=L*w
    section_value(A,np.array([0.,L])); section_value(I,np.array([0.,L]))
    h=np.stack([L-x,np.ones(n)],axis=1)
    F=h.T@(h*(wx/(E*section_value(I,x)))[:,None])
    G=np.array([[-1.,-L,1.,0.],[0.,-1.,0.,1.]])
    C=solve(F,G,assume_a='pos')
    Kb=G.T@C
    # Inner quadrature calculates shape functions at each outer point.
    s=x[:,None]*t[None,:]; ds=x[:,None]*w[None,:]
    J0=np.sum(ds*(x[:,None]-s)*(L-s)/(E*section_value(I,s)),axis=1)
    J1=np.sum(ds*(x[:,None]-s)/(E*section_value(I,s)),axis=1)
    N=np.column_stack([np.ones(n),x,np.zeros(n),np.zeros(n)])+np.column_stack([J0,J1])@C
    weight=wx*rho*section_value(A,x)
    Mb=N.T@(N*weight[:,None])
    Fa=np.sum(wx/(E*section_value(A,x)))
    ua=np.sum(ds/(E*section_value(A,s)),axis=1)/Fa
    Na=np.column_stack([1-ua,ua])
    Ka=np.array([[1,-1],[-1,1]])/Fa
    Ma=Na.T@(Na*weight[:,None])
    return combine(Ka,Kb,Ma,Mb)

def hermite_matrices(E,rho,L,A,I,n=8,stepwise=False):
    t,w=gauss(n); x=L*t; wx=L*w
    if stepwise:
        A0=float(A(L/2)); I0=float(I(L/2))
        A=lambda x:A0; I=lambda x:I0
    a=section_value(A,x); i=section_value(I,x)
    N=np.column_stack([1-3*t*t+2*t**3,L*(t-2*t*t+t**3),3*t*t-2*t**3,L*(-t*t+t**3)])
    B=np.column_stack([-6+12*t,L*(-4+6*t),6-12*t,L*(-2+6*t)])/L**2
    Na=np.column_stack([1-t,t]); Ba=np.array([-1,1])/L
    Kb=B.T@(B*(wx*E*i)[:,None]); Mb=N.T@(N*(wx*rho*a)[:,None])
    Ka=np.outer(Ba,Ba)*np.sum(wx*E*a); Ma=Na.T@(Na*(wx*rho*a)[:,None])
    return combine(Ka,Kb,Ma,Mb)

def combine(Ka,Kb,Ma,Mb):
    K=np.zeros((6,6)); M=K.copy(); a=np.ix_([0,3],[0,3]); b=np.ix_([1,2,4,5],[1,2,4,5])
    K[a]=Ka; K[b]=Kb; M[a]=Ma; M[b]=Mb
    return (K+K.T)/2,(M+M.T)/2

def rotate(K,M,phi):
    c,s=np.cos(phi),np.sin(phi)
    T=np.array([[c,s,0,0,0,0],[-s,c,0,0,0,0],[0,0,1,0,0,0],[0,0,0,c,s,0],[0,0,0,-s,c,0],[0,0,0,0,0,1]])
    return T.T@K@T,T.T@M@T

def rector(E,rho,L,b,h0,h1,n,method):
    h=lambda x:h0+(h1-h0)*x/L
    A=lambda x:b*h(x); I=lambda x:b*h(x)**3/12
    if method=='EC':return ec_matrices(E,rho,L,A,I,n)
    return hermite_matrices(E,rho,L,A,I,n,stepwise=method=='step')
