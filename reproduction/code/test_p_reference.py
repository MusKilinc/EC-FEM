import numpy as np
from verify_r2 import solve_model,mac,sampled,E,rho,b
from scipy.integrate import quad
# Uniform cantilever frequencies from characteristic roots, for bending only.
L=5.;h=.25; A=b*h;I=b*h**3/12
roots=np.array([1.87510406871196,4.69409113297417,7.85475743823761])
expected=roots**2*np.sqrt(E*I/(rho*A))/L**2/(2*np.pi)
r=solve_model('cantilever','p',p=14,h_ratio=1,slenderness=20)
np.testing.assert_allclose(r['freq'][:3],expected,rtol=1e-7)
np.testing.assert_allclose(r['disp'],-10000*L**3/(3*E*I)*1000,rtol=1e-9)
assert r['residual']<1e-7
for ratio in [.75,.5,.25,.1]:
 r=solve_model('cantilever','p',p=18,h_ratio=ratio,slenderness=20)
 exact=-10000*1000*quad(lambda x:(L-x)**2/(E*b*(h*(1+(ratio-1)*x/L))**3/12),0,L,epsabs=1e-16)[0]
 np.testing.assert_allclose(r['disp'],exact,rtol=1e-6)
 np.testing.assert_allclose(np.diag(mac(sampled(r),sampled(r))),1,rtol=1e-12)
print('PASS: analytical uniform first three frequencies, static deflection, residual; four tapered analytical deflections and self-MAC')
