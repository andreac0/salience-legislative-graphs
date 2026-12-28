"""One-command offline reproduction, including summaries and LaTeX tables."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def verify_data():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Data checksum mismatch: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4, help="parallel model workers")
    parser.add_argument("--pdf", action="store_true", help="compile report.tex using latexmk")
    parser.add_argument("--check", action="store_true", help="compare rounded tables to the reference run")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    verify_data()
    env = dict(os.environ, JOBS=str(args.jobs), MPLCONFIGDIR=str(ROOT / ".cache"),
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for script in ("assessments.py", "run_results.py", "report.py"):
        subprocess.run([sys.executable, "-B", script], cwd=ROOT, env=env, check=True)
    if args.pdf:
        subprocess.run(["latexmk", "-pdf", "-halt-on-error", "-interaction=nonstopmode",
                        "-outdir=outputs", "report.tex"], cwd=ROOT, check=True)
    if args.check:
        subprocess.run([sys.executable, "-B", "-m", "unittest", "-v", "test_replication"],
                       cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
