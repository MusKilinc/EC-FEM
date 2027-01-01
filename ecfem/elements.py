"""SymPy interface to the quadrature implementation used by the study."""
import numpy as np
import sympy as sp
from .kernel import ec_matrices, rotate


class VariableFrameElement:
    """Euler–Bernoulli member. Use a single local coordinate in [0,L].

    I_expr and A_expr are trusted SymPy expressions or numeric constants.
    n is the Gauss order for both inner and outer integration. The mass
    uses static axial and flexural interpolation. Frequencies are approximate.
    """
    def __init__(self, E, I_expr, A_expr, L, rho, *, n=24):
        self.E, self.L, self.rho = map(float, (E, L, rho))
        if not all(np.isfinite(v) and v > 0 for v in (self.E, self.L, self.rho)):
            raise ValueError("E, L and rho must be positive and finite")
        if not isinstance(n, int) or n < 4:
            raise ValueError("Use an integer quadrature order >= 4")
        self.n = n
        self.I_expr, self.A_expr = map(sp.sympify, (I_expr, A_expr))
        symbols = self.I_expr.free_symbols | self.A_expr.free_symbols
        if len(symbols) > 1:
            raise ValueError("Specify all parameters except the local coordinate")
        self.z = next(iter(symbols), sp.Symbol("z"))
        self.is_tapered = bool(symbols)

    def get_local_matrices(self):
        """Return K, M in the order u1,v1,theta1,u2,v2,theta2."""
        area = sp.lambdify(self.z, self.A_expr, 'numpy')
        inertia = sp.lambdify(self.z, self.I_expr, 'numpy')
        return ec_matrices(self.E, self.rho, self.L, area, inertia, self.n)

    def get_global_matrices(self, phi):
        """Rotate local matrices by the member angle in radians."""
        return rotate(*self.get_local_matrices(), phi)
