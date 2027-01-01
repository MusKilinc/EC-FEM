# Verification of the 2.0.0 release candidate

The original study files were held fixed. The scripts were run in a separate working copy starting with an empty results directory. The library was built as a wheel and installed in a separate target directory. Tests used Python 3.12.16 on Linux and the dependency versions in requirements.txt.

| Check | Result |
|---|---|
| Installed library | Four unit tests passed, including the prismatic limit, invalid section, kernel identity and all three example models |
| Study checks | Element invariants, analytical references, polynomial reference checks and legacy symbolic comparison passed |
| Recalculation | 18 non-timing CSVs agreed using absolute and relative tolerances of 1e-6, after matching convergence rows by case, method and subdivision count and omitting single-run times |
| Cost | 88 configurations × 30 trials. The same nine meshes met the residual and frequency thresholds with the fewest tested DOFs. Timing values remain environment-specific |
| Figures | Four main and four supplementary figures regenerated in PNG and PDF. Font rendering and automatic logarithmic tick positions can differ. The four archived main PNGs matched the manuscript images pixel for pixel |

## Numerical anchors

| Model | EC active DOFs, coarsest mesh | Fundamental frequency (Hz) | Vertical displacement (mm) |
|---|---:|---:|---:|
| Cantilever | 2 | 14.368273 | −3.194399 |
| Gable frame | 21 | 18.221290 | −1.502222 |
| Five-story frame | 150 | 4.162496 | Free vibration only |

For the gable frame at 93 DOFs and a depth ratio of 0.10 the maximum first-six frequency errors are 0.101% (EC) and 0.972% (hybrid). See [taper data](reproduction/results/gable_taper_r6.csv).

The axial sensitivity calculation multiplies axial stiffness in both the trial and reference models while keeping mass fixed. For the 8-to-16 refinement, the estimated EC order changes from 2.408 to 4.105 in the gable frame and from 2.194 to 4.149 in the five-story frame as the multiplier changes from 1 to 100. These are finite-interval observations. See [the complete series](reproduction/results/axial_order_r11.csv).

These checks address numerical consistency. They do not establish physical validity or independence from software and hardware.
