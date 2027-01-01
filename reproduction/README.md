# Static interpolation in the mass matrix of non-prismatic planar frames

Python code and tabulated results for the manuscript "Effect of Static-Equilibrium Mass Interpolation on the Modal
Accuracy of Non-Prismatic Planar Frames"
(M. Kilinc, M. Al-Anbagi). All results are computed with this code; no commercial
software is used.

## Run

For a fresh run, work in a separate copy of this folder. The commands below overwrite the local outputs. In the full repository, use the root reproduce.py instead.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python code/test_ecfem.py
python code/run_benchmarks.py
python code/verify_r2.py
python code/test_p_reference.py
python code/legacy_audit_r3.py
python code/nonlinear_profiles_r4.py
python code/shear_rotary_r4.py
python code/published_benchmark_r5.py
python code/static_checks_r6.py
python code/hybrid_frames_r6.py
python code/mass_ablation_r7.py
python code/axial_order_r11.py
python code/timing_r7.py 30
python code/figures_r8.py
python code/export_benchmark_inputs.py
```

## Where each result comes from

| Manuscript item | Script | File in results/ |
|---|---|---|
| Table 1, Fig. 2, Fig. S1 | run_benchmarks.py | convergence.csv, quadrature.csv |
| Table 2, Fig. 3, Fig. S2 | verify_r2.py | modal_mac.csv, mac_all_pairs.csv, p_convergence.csv, taper_sweep.csv |
| Table 3, Fig. 4 | timing_r7.py | timing_r7.csv, timing_trials_r7.csv, accuracy_targets_r7.csv |
| Table 4, Fig. S3, shear in the static examples | static_checks_r6.py | static_comparison_r6.csv, static_shear_r6.csv |
| Table 5 | nonlinear_profiles_r4.py | nonlinear_profiles_r4.csv |
| Section 4.9, Fig. S4 | shear_rotary_r4.py | shear_rotary_r4.csv |
| Table 6 | published_benchmark_r5.py | published_benchmark_r5.csv, closed_form_stiffness_r5.csv |
| Tables 7 and 8, end-restraint counts | hybrid_frames_r6.py | hybrid_frames_r6.csv, gable_taper_r6.csv, mass_choice_by_bc_r6.csv |
| Section 4.11, separate flexural and axial mass | mass_ablation_r7.py | mass_ablation_r7.csv |
| Section 5, convergence order in the frames | axial_order_r11.py | axial_order_r11.csv |
| Figs. 1 to 4 and S1 to S4 | figures_r8.py | fig1_geometry to fig4_cost, figS1_quadrature to figS4_shear (PNG, PDF) |

Supplementary figures:
- Fig. S1: EC mass matrix error relative to 160-point quadrature; the dotted line marks 24 points.
- Fig. S2: frequency errors and 1 - MAC for four subdivisions per segment; zero values are floored for the log scales.
- Fig. S3: midpoint-prismatic deflections relative to EC (static examples, Section 4.7).
- Fig. S4: (a) frequency reduction due to shear deformation and rotary inertia at a depth ratio of 0.50; (b) shear deflection relative to bending deflection.

Wall times depend on the machine; results/runtime_environment_r7.txt records the one used.
The published frequencies are transcribed from Tables 1 and 2 of
https://doi.org/10.1016/j.compstruc.2019.106106. Geometries of the static examples follow
Figures 3.6 to 3.9 of the 2017 thesis, national record 476247.
In the code, "smooth" is the continuous Hermite element, "step" or "classic" the
midpoint-prismatic element, and "portal9" the gable frame.

The folder legacy/ holds the authors' earlier code. Only its closed-form element
matrices and symbolic element are used, by legacy_audit_r3.py and mesh_r3.py.

## Notes

- Timings: 30 trials per configuration in a new random order each round. They were collected in a shared execution
  environment, and another short verification calculation ran during part of the session, so the recorded
  distributions are descriptive rather than isolated hardware benchmarks.
- The build_s and solve_s columns of convergence.csv are single-run diagnostics and are not used in Table 3.
- Script names keep the version in which each calculation was last changed.
- Gupta (1985) was reviewed via the publisher abstract; full-text equivalence to the current EC method is not asserted. See DOI 10.1061/(ASCE)0733-9445(1985)111:1(19); erratum DOI 10.1061/(ASCE)0733-9445(1985)111:11(2516).
