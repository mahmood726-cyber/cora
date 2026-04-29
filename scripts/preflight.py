"""Preflight: verify external prereqs for CoRA Plan 1 (engine).

Prereqs checked:
  1. Pairwise70 data root resolvable (env CORA_PAIRWISE70_ROOT or default candidates)
  2. >=10 .rda files inside Pairwise70 data root
  3. R 4.5.2 Rscript executable (env CORA_RSCRIPT or default candidates)
  4. R `meta` package importable (used for Tier-(i) cross-validation in Task 11)
  5. Python: pyreadr, numpy, scipy, pandas, pytest importable

Exits 0 on green, 1 on any red with a specific user-action message per check.

sentinel:skip-file P0-hardcoded-local-path — candidate fallbacks guarded by env-var priority; hardcoded paths are config, not deployment.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path


PAIRWISE70_CANDIDATES = [
    os.environ.get("CORA_PAIRWISE70_ROOT"),
    r"C:\Projects\Pairwise70\data",
    r"D:\Projects\Pairwise70\data",
]
RSCRIPT_CANDIDATES = [
    os.environ.get("CORA_RSCRIPT"),
    r"C:\Program Files\R\R-4.5.2\bin\Rscript.exe",
    shutil.which("Rscript"),
]


def first_existing(candidates, kind):
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    return None


def main():
    fails = []

    p70 = first_existing(PAIRWISE70_CANDIDATES, "dir")
    if p70 is None:
        fails.append("Pairwise70 data root: set CORA_PAIRWISE70_ROOT or place at C:\\Projects\\Pairwise70\\data")
    else:
        rda = list(p70.glob("*_data.rda"))
        if len(rda) < 10:
            fails.append(f"Pairwise70 data root {p70} has only {len(rda)} .rda files; expected >=10")
        else:
            print(f"OK  Pairwise70 root: {p70} ({len(rda)} .rda files)")

    rscript = first_existing(RSCRIPT_CANDIDATES, "file")
    if rscript is None:
        fails.append("Rscript: set CORA_RSCRIPT or install R 4.5.2 to default Windows path")
    else:
        try:
            r = subprocess.run(
                [str(rscript), "-e", "if (!requireNamespace('meta', quietly=TRUE)) quit(status=2); cat('OK')"],
                capture_output=True, text=True, timeout=30,
            )
            if r.returncode != 0:
                fails.append("R `meta` package missing - run: install.packages('meta')")
            else:
                print(f"OK  Rscript: {rscript}; `meta` package present")
        except (subprocess.TimeoutExpired, OSError) as e:
            fails.append(f"Rscript invocation failed: {e}")

    for mod in ("pyreadr", "numpy", "scipy", "pandas", "pytest"):
        try:
            __import__(mod)
            print(f"OK  python:{mod}")
        except ImportError:
            fails.append(f"python: missing `{mod}` - run `pip install {mod}`")

    if fails:
        print("\nFAIL - Plan 1 cannot start until these are fixed:")
        for f in fails:
            print(f"  - {f}")
        sys.exit(1)
    print("\nALL GREEN - Plan 1 may proceed to Task 1.")


if __name__ == "__main__":
    main()
