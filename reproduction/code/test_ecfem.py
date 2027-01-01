import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh
from ecfem_r1 import ec_matrices,hermite_matrices
E=200e9;rho=7850;L=5;b=.2
def check(cond,desc):
    assert cond,desc
    print('PASS:',desc)
for h0,h1 in ((.4,.4),(.4,.2),(.4,.08)):
    A=lambda x:b*(h0+(h1-h0)*x/L)
    I=lambda x:b*(h0+(h1-h0)*x/L)**3/12
    K,M=ec_matrices(E,rho,L,A,I,48)
    r=np.array([[1,0,0,1,0,0],[0,1,0,0,1,0],[0,0,1,0,L,1]]).T
    check(np.linalg.norm(K@r)/np.linalg.norm(K)<1e-12,'rigid body modes')
    check(np.min(eigh(M,eigvals_only=True))>0,'positive definite mass')
    mass=quad(lambda x:rho*A(x),0,L)[0]
    for v in r[:,:2].T: check(np.isclose(v@M@v,mass,rtol=1e-12),'rigid translation mass')
    tip=-10000*quad(lambda x:(L-x)**2/(E*I(x)),0,L,epsabs=1e-18)[0]
    u=np.linalg.solve(K[3:,3:],np.array([0,-10000,0]))
    check(np.isclose(u[1],tip,rtol=1e-10),'Castigliano cantilever displacement')
    ax=quad(lambda x:1/(E*A(x)),0,L,epsabs=1e-18)[0]
    check(np.isclose(K[0,0],1/ax,rtol=1e-10),'axial flexibility')
    if h0==h1:
        Kh,Mh=hermite_matrices(E,rho,L,A,I)
        check(np.allclose(K,Kh,rtol=1e-10,atol=1e-5),'prismatic stiffness limit')
        check(np.allclose(M,Mh,rtol=1e-10,atol=1e-9),'prismatic mass limit')
print('All tests passed.')
