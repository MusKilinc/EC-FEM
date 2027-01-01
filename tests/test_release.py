import unittest
import sys
from pathlib import Path
import numpy as np
import ecfem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'examples'))
from benchmark import run


class ReleaseTests(unittest.TestCase):
    def test_kernel(self):
        self.assertEqual((ROOT/'reproduction/code/ecfem_r1.py').read_text(),
                         (Path(ecfem.__file__).parent/'kernel.py').read_text())

    def test_uniform(self):
        args = (200e9, .2*.4**3/12, .08, 5., 7850)
        for a,b in zip(ecfem.VariableFrameElement(*args).get_local_matrices(),
                       ecfem.PrismaticFrameElement(*args).get_local_matrices()):
            np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-6)

    def test_invalid_section(self):
        with self.assertRaises(ValueError):
            ecfem.VariableFrameElement(200e9, 1., -1., 5., 7850).get_local_matrices()

    def test_models(self):
        for case in ('cantilever', 'portal9', 'multistory'):
            with self.subTest(case=case):
                run(case)
