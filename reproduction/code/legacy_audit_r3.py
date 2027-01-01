"""Extract pure functions/classes from user legacy source without running plot/demo blocks."""
import ast
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from ecfem_r1 import rector
ROOT=Path(__file__).resolve().parents[1]
def extract(path, names, ns):
    tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    subset=ast.Module(body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names],type_ignores=[])
    assert len(subset.body)==len(names)
    exec(compile(subset,str(path),'exec'),ns)
    return ns
def source_frame():
    return extract(ROOT/'legacy/frame2d.py',{'calculate_beam_frame_stiffness_matrix','calculate_beam_frame_mass_matrix','calculate_transformation_matrix'},{'np':np})
def source_step():
    return extract(ROOT/'legacy/alltest.py',{'StepwiseSystem'},{'np':np,'eigh':eigh})['StepwiseSystem']
def main():
    source=source_frame();L=3.2;E=200e9;b=.25;h=.4;rho=7850
    K=source['calculate_beam_frame_stiffness_matrix'](E,b*h,b*h**3/12,L)
    M=source['calculate_beam_frame_mass_matrix'](rho,b*h,L)
    Ke,Me=rector(E,rho,L,b,h,h,8,'EC')
    np.testing.assert_allclose(K,Ke,rtol=1e-12,atol=1e-5)
    bend=[1,2,4,5]
    np.testing.assert_allclose(M[np.ix_(bend,bend)],Me[np.ix_(bend,bend)],rtol=1e-12,atol=1e-8)
    print('PASS legacy frame stiffness and bending mass vs EC constant-section limit')
    print('Legacy axial mass block:',M[np.ix_([0,3],[0,3])])
    print('Consistent EC axial mass block:',Me[np.ix_([0,3],[0,3])])
    cls=source_step()
    for n in [1,2,5,10,25,50,100]:
        s=cls(n,5,.4,.2,.2,E,rho);F=np.zeros(s.dof);F[-2]=-10000
        u=s.solve_static(F);f=s.solve_dynamic(2)
        print(n,u[-2]*1000,*f)
    import sympy as sp
    from scipy.integrate import fixed_quad
    cls=extract(ROOT/'legacy/alltest.py',{'VariableBeamElement'},{'np':np,'sp':sp,'fixed_quad':fixed_quad})['VariableBeamElement']
    z=sp.symbols('z'); h=sp.Rational(2,5)-z/25
    K,M=cls(200e9,h**3/60,h/5,5,7850).calculate_matrices()
    K0,M0=rector(200e9,7850,5,.2,.4,.2,24,'EC'); ix=[1,2,4,5]
    K0=K0[np.ix_(ix,ix)];M0=M0[np.ix_(ix,ix)]
    ek=np.linalg.norm(K-K0)/np.linalg.norm(K0);em=np.linalg.norm(M-M0)/np.linalg.norm(M0)
    assert max(ek,em)<1e-9
    print('PASS symbolic tapered bending matrix cross-check; relative K, M:',ek,em)
if __name__=='__main__':main()
