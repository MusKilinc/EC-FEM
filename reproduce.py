"""Run the paper workflows in a new directory, preserving archived measurements."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "reproduction"
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
SCRIPTS = """test_ecfem run_benchmarks verify_r2 test_p_reference legacy_audit_r3
nonlinear_profiles_r4 shear_rotary_r4 published_benchmark_r5 static_checks_r6
hybrid_frames_r6 mass_ablation_r7 axial_order_r11 export_benchmark_inputs""".split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["quick", "figures", "full"])
    parser.add_argument("--out", type=Path, help="New work directory. Must not exist.")
    args = parser.parse_args()
    work = (args.out or ROOT / "runs" / args.mode).resolve()
    if SOURCE in work.parents or work.exists():
        parser.error("Choose a new --out directory outside reproduction/")
    work.mkdir(parents=True)
    for folder in ("legacy", "code"):
        shutil.copytree(SOURCE / folder, work / folder, ignore=shutil.ignore_patterns("__pycache__"))
    out = work / "results"
    out.mkdir()
    env = dict(os.environ, **{key: "1" for key in THREADS}, MPLBACKEND="Agg")

    def execute(script, *args):
        print("Running", script, flush=True)
        subprocess.run([sys.executable, str(work / "code" / (script + ".py")), *args],
                       cwd=work, env=env, check=True)

    if args.mode == "quick":
        execute("test_ecfem")
        execute("test_p_reference")
    elif args.mode == "figures":
        for csv in (SOURCE / "results").glob("*.csv"):
            shutil.copy2(csv, out)
        execute("figures_r8")
    else:
        for script in SCRIPTS:
            execute(script)
        execute("timing_r7", "30")
        execute("figures_r8")
        from validate import compare
        compare(out)
    print("Completed in", work)


if __name__ == "__main__":
    main()
