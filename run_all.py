#!/usr/bin/env python3
"""
run_all.py - one command that runs the whole CIS 4930 Group 06 project in order.

    python3 run_all.py            # full run, same settings as the final report (about 6-7 hours)
    python3 run_all.py --list     # print the steps and time estimates without running anything

Steps, in order:
    1. preprocess.py   deduplicate the official CSVs and write processed/ (used by E3)
    2. E1              imbalance benchmark, 5-fold CV on the training partition
    3. E6              Wilcoxon significance tests on the E1 folds (needs E1)
    4. E2              rare-family subsampling thresholds
    5. E3              leave-one-attack-out
    6. E4              transfer matrix
    7. E5              rule extraction / synthetic-only leaves
    8. Report figures  make_report_figures.py: Table 2, Fig. 1, Fig. 2 and the E6 counts

Each step is run as its own Python process, with its normal progress output
shown live in this terminal. Before each step this script prints an estimated
time, and after each step it prints how long the step actually took and an
updated estimate for the rest of the run.

Every experiment script saves results as it goes and skips configurations that
are already finished, so if the full run is interrupted, running this script
again continues where it stopped.

Requirements: the two official UNSW-NB15 CSVs in data/ and the packages in
requirements.txt and requirements-e6.txt (see README.md).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable  # use the same Python interpreter that launched this script

DATA_FILES = [ROOT / "data" / "UNSW_NB15_training-set.csv",
              ROOT / "data" / "UNSW_NB15_testing-set.csv"]
REQUIRED_PACKAGES = ["numpy", "pandas", "sklearn", "imblearn", "xgboost", "scipy", "matplotlib"]


# --------------------------------------------------------------------------
# Step definitions
# --------------------------------------------------------------------------
# Each step is (name, description, estimated minutes, list of commands).
# The minute estimates are from our runs on a 10-12 core laptop (Apple M2 Pro,
# 16 GB RAM); they are only a guide and are corrected as the run goes.

def full_steps():
    """Same settings that produced the numbers in the final report."""
    e1_dir = ROOT / "results" / "e1"
    e1_cmd = [PY, "run_e1.py", "--tasks", "multiclass", "--out-dir", "results/e1"]
    if (e1_dir / "manifest.json").exists():
        e1_cmd.append("--resume")  # continue an interrupted E1 instead of refusing to overwrite it

    return [
        ("Preprocessing", "deduplicate both partitions, encode features, write processed/", 1,
         [[PY, "preprocess.py"]]),
        ("E1: imbalance benchmark", "4 classifiers x 6-7 methods, 5-fold CV (130 folds)", 80,
         [e1_cmd]),
        ("E6: significance tests", "Wilcoxon signed-rank + Holm on the E1 folds", 1,
         [[PY, "run_e6.py", "--input-dir", "results/e1", "--out-dir", "results/e6",
           "--tasks", "multiclass"]]),
        # E2 is split in two because SMOTE on family labels needs a lot of memory.
        # On a 16 GB laptop the run was killed during Backdoor, so (as stated in the
        # report) SMOTE is used for Worms and Shellcode only.
        ("E2: rare-family thresholds", "random forest, 1 seed, 4 families x 5 sizes", 45,
         [[PY, "run_e2.py", "--raw", "--out", "results/e2_raw.csv", "--classifiers", "random_forest",
           "--methods", "none", "class_weights", "smote", "--seeds", "0",
           "--families", "Worms", "Shellcode"],
          [PY, "run_e2.py", "--raw", "--out", "results/e2_rest.csv", "--classifiers", "random_forest",
           "--methods", "none", "class_weights", "--seeds", "0",
           "--families", "Backdoor", "Analysis"]]),
        ("E3: leave-one-attack-out", "9 families x 4 classifiers x 6 methods (216 runs)", 115,
         [[PY, "e3_leave_one_out.py"]]),
        ("E4: transfer matrix", "train on Normal + 1 family, test on all 9 (RF, XGBoost; none, SMOTE)", 40,
         [[PY, "e4_transfer.py"]]),
        ("E5: rule extraction", "decision tree and random forest x 6 methods", 90,
         [[PY, "e5_rules.py"]]),
        ("Report figures", "summary tables and figures used in the report (no training)", 1,
         [[PY, "make_report_figures.py"]]),
    ]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def fmt(minutes: float) -> str:
    """Format a number of minutes as '1 h 25 min' or '7 min'."""
    minutes = max(0, round(minutes))
    h, m = divmod(minutes, 60)
    return f"{h} h {m} min" if h else f"{m} min"


def check_setup() -> bool:
    """Stop early with a clear message if the data or a package is missing."""
    ok = True
    for f in DATA_FILES:
        if not f.exists():
            print(f"  MISSING: {f.relative_to(ROOT)}")
            ok = False
    if not ok:
        print("  Download the official UNSW-NB15 training and testing CSVs and put them in data/ (see README.md).")
    packages_ok = True
    for pkg in REQUIRED_PACKAGES:
        try:
            __import__(pkg)
        except Exception as exc:  # ImportError, or XGBoost failing to load libomp on macOS
            print(f"  PACKAGE PROBLEM: {pkg} ({exc.__class__.__name__}: {exc})")
            packages_ok = ok = False
    if not packages_ok:
        print("  Install with: python3 -m pip install -r requirements.txt -r requirements-e6.txt")
        print("  On macOS, XGBoost also needs: brew install libomp")
    return ok


def banner(text: str) -> None:
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78, flush=True)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Run the whole project in order.")
    ap.add_argument("--list", action="store_true", help="show the steps and estimates, then exit")
    args = ap.parse_args()

    steps = full_steps()
    total_est = sum(s[2] for s in steps)

    banner("CIS 4930 Group 06: full run (report settings)")
    for i, (name, desc, est, _) in enumerate(steps, 1):
        print(f"  [{i}/{len(steps)}] {name:<28} ~{fmt(est):>12}   {desc}")
    print(f"\n  Estimated total time: about {fmt(total_est)} (laptop estimate; updated as steps finish)")
    if args.list:
        return 0

    print("\nChecking data files and packages...")
    if not check_setup():
        return 2
    print("  OK")

    if (ROOT / "results" / "e6").exists() and any((ROOT / "results" / "e6").iterdir()):
        # E6 never overwrites earlier output, so skip it if it has already been run.
        steps = [s for s in steps if not s[0].startswith("E6")]
        print("  results/e6 already exists, so E6 will be skipped (delete that folder to rerun it).")

    start = time.time()
    done_est = done_real = 0.0
    failed = []

    for i, (name, desc, est, commands) in enumerate(steps, 1):
        # Scale the remaining estimate by how fast this machine has been so far.
        speed = (done_real / done_est) if done_est else 1.0
        remaining = sum(s[2] for s in steps[i - 1:]) * speed
        banner(f"[{i}/{len(steps)}] {name}: {desc}\n"
               f"      estimated for this step: {fmt(est * speed)}   |   estimated remaining overall: {fmt(remaining)}")

        if name.startswith("E6") and any(f.startswith("E1") for f in failed):
            print("Skipping E6 because E1 did not finish.")
            failed.append(name)
            continue

        t0 = time.time()
        step_ok = True
        for cmd in commands:
            # Output from the experiment script (its own progress lines) streams straight to the terminal.
            result = subprocess.run(cmd, cwd=ROOT)
            # E6 exits with 1 when some planned comparisons were unavailable; results are still written.
            if result.returncode not in (0, 1) or (result.returncode == 1 and not name.startswith("E6")):
                print(f"\n!! {name} stopped with exit code {result.returncode}. Moving on to the next step.")
                step_ok = False
                break
        minutes = (time.time() - t0) / 60
        done_est += est
        done_real += minutes

        if step_ok:
            print(f"\n>> {name} completed in {fmt(minutes)} "
                  f"(elapsed so far: {fmt((time.time() - start) / 60)})", flush=True)
        else:
            failed.append(name)

    banner(f"All steps finished in {fmt((time.time() - start) / 60)}")
    print("Results tables are in results/ and figures in figures/ and results/ (see README.md).")
    if failed:
        print("These steps did not finish: " + ", ".join(failed))
        print("Fix the error shown above and run this script again; finished work is kept and skipped.")
        return 1
    print("Every step completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())