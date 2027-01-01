# EC-FEM

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25875719.svg)](https://doi.org/10.5281/zenodo.25875719)

**Static-equilibrium interpolation for non-prismatic Euler–Bernoulli beams and planar frames**

Muslum Kilinc and Mustafa Al-Anbagi

This repository accompanies *Effect of Static-Equilibrium Mass Interpolation on the Modal Accuracy of Non-Prismatic Planar Frames*. It contains an installable Python library and a stand-alone [reproduction package](reproduction/README.md) for Tables 1–8, Figs. 1–4 and Figs. S1–S4.

![Cantilever, gable frame and five-story frame benchmarks](reproduction/results/fig1_geometry.png)

## What the method predicts

For straight, linearly elastic members with positive section area and second moment of area, the static equilibrium field gives the exact end stiffness within Euler–Bernoulli theory when integrated exactly. Computed matrices are subject to quadrature and round-off. Distributed loads require consistent nodal loads. Interior displacements under distributed loads also require a particular solution.

Mass interpolation uses the static displacement field. Natural frequencies remain approximate. For example, the one-element cantilever gives a tip displacement of −3.194399 mm and a fundamental frequency of 14.368273 Hz. The independent polynomial reference gives 14.188063 Hz. Check mesh convergence for the modes of interest. The core EC model excludes shear deformation and rotary inertia.

## Install from a checkout

Use Python 3.12 for the archived study. From the repository root, create an environment with `python -m venv .venv` and activate it with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in PowerShell.

```sh
python -m pip install -r requirements.txt
python -m pip install .
python -m unittest discover -s tests
python examples/01_cantilever_validation.py
python examples/02_portal_frame.py
python examples/03_multistory_frame.py
```

The wheel contains the library. Keep the full checkout for examples, tests and archived data. The examples read exported geometry, assemble the three coarse models and compare available frequencies and loaded tip or ridge displacements with the archived EC rows.

## Use the library

```python
import numpy as np
from scipy.linalg import eigvalsh
from ecfem import ec_matrices

L = 5.0
def depth(x):
    return 0.4 - 0.2 * x / L

K, M = ec_matrices(200e9, 7850, L,
                   lambda x: 0.2 * depth(x),
                   lambda x: 0.2 * depth(x)**3 / 12, n=24)
free = np.ix_([4, 5], [4, 5])  # transverse displacement and rotation at the tip
tip_mm = 1000 * np.linalg.solve(K[free], [-10000., 0.])[0]
frequencies = np.sqrt(eigvalsh(K[free], M[free])) / (2*np.pi)
print(tip_mm, frequencies)
```

Use consistent SI units. Local DOFs are [u1, v1, θ1, u2, v2, θ2]. Supply vectorized section functions over each local interval [0,L]. Place boundaries at profile breaks. Check integration order for steep profiles. The SymPy interface `VariableFrameElement(E, I_expr, A_expr, L, rho, n=24)` uses the same kernel. Use only trusted expressions.

## Reproduce the paper

| Command | Output |
|---|---|
| `python reproduce.py quick` | Element checks and independent reference tests |
| `python reproduce.py figures` | Eight figures from archived CSVs, including the reported timing data |
| `python reproduce.py full` | Fresh numerical results, 30 timing trials per configuration, figures and consistency checks |

Each command writes to a new folder under `runs/`. Supply a fresh path such as `--out runs/second` to repeat a run. The original data stay in [reproduction/results](reproduction/results). Timing measurements depend on hardware, load and numerical libraries. The figure-only workflow preserves the original timing distributions.

The [study guide](reproduction/README.md) maps each table and figure to its source. The scripts implement the original study independently of the package installation. A test checks that the installed numerical kernel matches the archived source. The stand-alone study uses the same input models as the examples. Its older script suffixes identify calculation history.

See [verification results](VERIFICATION.md) for tested tolerances and reference values.

## Citation and license

Use [CITATION.cff](CITATION.cff) and record the exact tag or commit used. The manuscript title identifies the associated work. See [changes since 1.0](CHANGELOG.md) before comparing older results. Code is distributed under the [MIT license](LICENSE). The study guide identifies the sources of the published benchmark frequencies and thesis geometries. Cite these sources when reusing the corresponding material.
