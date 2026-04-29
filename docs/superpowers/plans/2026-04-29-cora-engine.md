# CoRA Engine Implementation Plan (Plan 1 of 3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship the CoRA engine — scope filter, three causal tiers, four flip rungs, atlas.csv, and a 10-MA bit-exact numerical baseline — tagged `v0.1.0-engine`. This is the foundation Plan 2 (validation γ→β→α) and Plan 3 (dashboard + paper + E156) build on.

**Architecture:** Python package `cora` reads Pairwise70 `.rda` files via `pyreadr`, filters to binary-outcome MAs with control-arm baseline-risk SD > 0.1, computes Tier (i) RD pooling, Tier (ii) g-formula on empirical baseline-risk distribution (PRIMARY), Tier (iii) skeleton (full IHME mapping deferred to Plan 2), then computes the four-rung "causally misleading" hierarchy per MA. Outputs `atlas.csv`. R 4.5.2 `meta` package is the cross-validation oracle for Tier (i) at `tol=1e-6`. Sentinel pre-push hook installed from Task 2. No hardcoded paths — all roots come from env vars with candidate-root discovery, fail-closed if absent.

**Tech Stack:** Python 3.13, `pyreadr` (RDA reader), `numpy`, `scipy.stats`, `pandas`, `pytest`, R 4.5.2 with `meta` package (cross-validation only). Sentinel hook from `C:\Sentinel\`. Atlas pattern matched against `responder-floor-atlas` and `repro-floor-atlas`.

**Spec:** `docs/superpowers/specs/2026-04-29-cora-design.md` (commit `8d461fc`).

**Plan-2 boundary:** Tier (iii) IHME enrichment, γ simulation, β IPD subset, α AACT forward validation. **Plan-3 boundary:** dashboard, Nature Medicine paper draft, E156 Methods Note.

---

### Task 0: Preflight external prereq check

**Why:** Per `lessons.md` "Preflight external prereqs BEFORE starting a multi-task plan" — we need Pairwise70 data on disk and R available BEFORE writing any code that depends on them. Fail closed with a specific user-action list if anything is missing.

**Files:**
- Create: `C:\Projects\cora\scripts\preflight.py`

- [ ] **Step 1: Create the preflight script**

```python
# C:\Projects\cora\scripts\preflight.py
"""Preflight: verify external prereqs for CoRA Plan 1 (engine).

Prereqs checked:
  1. Pairwise70 data root resolvable (env CORA_PAIRWISE70_ROOT or default candidates)
  2. >=10 .rda files inside Pairwise70 data root
  3. R 4.5.2 Rscript executable (env CORA_RSCRIPT or default candidates)
  4. R `meta` package importable (used for Tier-(i) cross-validation in Task 11)
  5. Python: pyreadr, numpy, scipy, pandas, pytest importable

Exits 0 on green, 1 on any red with a specific user-action message per check.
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
            fails.append(f"Pairwise70 data root {p70} has only {len(rda)} .rda files; expected ≥10")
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
                fails.append("R `meta` package missing — run: install.packages('meta')")
            else:
                print(f"OK  Rscript: {rscript}; `meta` package present")
        except (subprocess.TimeoutExpired, OSError) as e:
            fails.append(f"Rscript invocation failed: {e}")

    for mod in ("pyreadr", "numpy", "scipy", "pandas", "pytest"):
        try:
            __import__(mod)
            print(f"OK  python:{mod}")
        except ImportError:
            fails.append(f"python: missing `{mod}` — run `pip install {mod}`")

    if fails:
        print("\nFAIL — Plan 1 cannot start until these are fixed:")
        for f in fails:
            print(f"  - {f}")
        sys.exit(1)
    print("\nALL GREEN — Plan 1 may proceed to Task 1.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run preflight; resolve every red item before continuing**

```bash
mkdir -p C:/Projects/cora/scripts
python C:/Projects/cora/scripts/preflight.py
```

Expected on green: `ALL GREEN — Plan 1 may proceed to Task 1.` exit 0.

If any red, fix it (install package, set env var, install R `meta`, etc.) and re-run. Do not start Task 1 with any red.

- [ ] **Step 3: Commit**

```bash
cd C:/Projects/cora && git add scripts/preflight.py && git commit -m "task0: preflight prereq check (Pairwise70, Rscript+meta, py deps)"
```

---

### Task 1: Repo scaffold

**Files:**
- Create: `C:\Projects\cora\pyproject.toml`
- Create: `C:\Projects\cora\pytest.ini`
- Create: `C:\Projects\cora\.gitignore`
- Create: `C:\Projects\cora\src\cora\__init__.py`
- Create: `C:\Projects\cora\tests\__init__.py`
- Create: `C:\Projects\cora\tests\test_smoke.py`

- [ ] **Step 1: Write `pyproject.toml`**

```toml
# C:\Projects\cora\pyproject.toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "cora"
version = "0.0.1"
description = "Causal Reproduction Atlas — fifth Pairwise70 atlas"
requires-python = ">=3.10"
dependencies = ["numpy>=1.26", "scipy>=1.11", "pandas>=2.1", "pyreadr>=0.5"]

[project.optional-dependencies]
dev = ["pytest>=7", "pytest-cov"]

[tool.setuptools.packages.find]
where = ["src"]
```

- [ ] **Step 2: Write `pytest.ini`**

```ini
# C:\Projects\cora\pytest.ini
[pytest]
testpaths = tests
python_files = test_*.py
addopts = -ra --strict-markers
markers =
    slow: marks tests as slow (deselect with '-m "not slow"')
    requires_r: marks tests that need Rscript on PATH
```

- [ ] **Step 3: Write `.gitignore`**

```gitignore
# C:\Projects\cora\.gitignore
__pycache__/
*.pyc
.pytest_cache/
.coverage
build/
dist/
*.egg-info/
PROGRESS.md
sentinel-findings.md
sentinel-findings.jsonl
STUCK_FAILURES.md
STUCK_FAILURES.jsonl
outputs/atlas.csv
outputs/scope_baseline.json
.venv/
```

- [ ] **Step 4: Write `src/cora/__init__.py`**

```python
# C:\Projects\cora\src\cora\__init__.py
"""CoRA — Causal Reproduction Atlas (Plan 1 engine)."""
__version__ = "0.0.1"
```

- [ ] **Step 5: Write the smoke test**

```python
# C:\Projects\cora\tests\__init__.py
```

```python
# C:\Projects\cora\tests\test_smoke.py
import cora

def test_version_exposed():
    assert cora.__version__ == "0.0.1"
```

- [ ] **Step 6: Install editable + run smoke**

```bash
cd C:/Projects/cora && pip install -e .[dev] && pytest -q
```

Expected: `1 passed`.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml pytest.ini .gitignore src/cora/__init__.py tests/__init__.py tests/test_smoke.py
git commit -m "task1: repo scaffold (pyproject, pytest, gitignore, smoke)"
```

---

### Task 2: Install Sentinel pre-push hook

**Why:** Per `rules.md` "Sentinel pre-push hook" — every CoRA repo ships with the hook from day 1. Catches hardcoded paths, placeholder secrets, leaked configs before they reach GitHub.

**Files:** none in repo (Sentinel installs `.git/hooks/pre-push` outside the worktree).

- [ ] **Step 1: Install hook**

```bash
python -m sentinel install-hook --repo C:/Projects/cora
```

Expected: `Installed pre-push hook → C:/Projects/cora/.git/hooks/pre-push`.

- [ ] **Step 2: Verify hook fires on a baseline scan**

```bash
cd C:/Projects/cora && python -m sentinel scan --repo .
```

Expected: `0 BLOCK, 0 WARN` (or only WARNs we accept; zero BLOCK is required).

- [ ] **Step 3: Commit a marker file recording hook installation**

```markdown
<!-- C:\Projects\cora\docs\sentinel-installed.md -->
Sentinel pre-push hook installed 2026-04-29 (Plan 1 Task 2).
Repo policy: 0 BLOCK at every release tag. WARNs reviewed per release.
```

```bash
git add docs/sentinel-installed.md && git commit -m "task2: Sentinel pre-push hook installed (0 BLOCK policy)"
```

---

### Task 3: Pairwise70 root resolver

**Files:**
- Create: `C:\Projects\cora\src\cora\io\__init__.py`
- Create: `C:\Projects\cora\src\cora\io\paths.py`
- Create: `C:\Projects\cora\tests\io\__init__.py`
- Create: `C:\Projects\cora\tests\io\test_paths.py`

**Why:** Per `lessons.md` "Do not hardcode one drive" — root resolution comes from env var with candidate-root discovery, fails closed if absent.

- [ ] **Step 1: Write the failing test**

```python
# C:\Projects\cora\tests\io\__init__.py
```

```python
# C:\Projects\cora\tests\io\test_paths.py
import os
from pathlib import Path
import pytest
from cora.io.paths import resolve_pairwise70_root


def test_env_var_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("CORA_PAIRWISE70_ROOT", str(tmp_path))
    assert resolve_pairwise70_root() == tmp_path


def test_fail_closed_when_no_candidate_resolves(monkeypatch):
    monkeypatch.delenv("CORA_PAIRWISE70_ROOT", raising=False)
    with pytest.raises(FileNotFoundError, match="Pairwise70 root not found"):
        resolve_pairwise70_root(candidates=("/no/such/path1", "/no/such/path2"))
```

- [ ] **Step 2: Run test, expect ImportError**

```bash
cd C:/Projects/cora && pytest tests/io/test_paths.py -v
```

Expected: collection error — `ModuleNotFoundError: cora.io.paths`.

- [ ] **Step 3: Implement**

```python
# C:\Projects\cora\src\cora\io\__init__.py
```

```python
# C:\Projects\cora\src\cora\io\paths.py
"""Candidate-root path discovery for external data on Windows.

Per lessons.md: never hardcode one drive. Env vars override; defaults
fall through to common Windows locations; fail closed if nothing resolves.
"""
import os
from pathlib import Path

_DEFAULT_PAIRWISE70_CANDIDATES = (
    r"C:\Projects\Pairwise70\data",
    r"D:\Projects\Pairwise70\data",
)


def resolve_pairwise70_root(candidates=_DEFAULT_PAIRWISE70_CANDIDATES) -> Path:
    env = os.environ.get("CORA_PAIRWISE70_ROOT")
    chain = (env,) + tuple(candidates) if env else tuple(candidates)
    for c in chain:
        if c and Path(c).exists():
            return Path(c)
    raise FileNotFoundError(
        "Pairwise70 root not found. Set CORA_PAIRWISE70_ROOT or place data at "
        + " or ".join(candidates)
    )
```

- [ ] **Step 4: Run test, expect pass**

```bash
pytest tests/io/test_paths.py -v
```

Expected: `2 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/cora/io/__init__.py src/cora/io/paths.py tests/io/__init__.py tests/io/test_paths.py
git commit -m "task3: Pairwise70 root resolver (env + candidate chain, fail closed)"
```

---

### Task 4: Pairwise70 loader — list MAs

**Files:**
- Create: `C:\Projects\cora\src\cora\io\pairwise70_loader.py`
- Create: `C:\Projects\cora\tests\io\test_pairwise70_loader.py`

**Why:** Pairwise70 stores one `.rda` per Cochrane review; each `.rda` contains a data frame keyed by `Analysis.group + Analysis.number + Subgroup.number`. We need a thin lister that returns review IDs without loading every row.

- [ ] **Step 1: Write the failing test**

```python
# C:\Projects\cora\tests\io\test_pairwise70_loader.py
from cora.io.pairwise70_loader import list_review_ids


def test_list_review_ids_returns_at_least_100():
    ids = list_review_ids()
    assert len(ids) >= 100, f"expected >=100 review ids, got {len(ids)}"
    # Cochrane IDs are CDXXXXXX_pubN
    assert all(i.startswith("CD") and "_pub" in i for i in ids[:5])
```

- [ ] **Step 2: Run, expect ImportError**

```bash
pytest tests/io/test_pairwise70_loader.py -v
```

- [ ] **Step 3: Implement**

```python
# C:\Projects\cora\src\cora\io\pairwise70_loader.py
"""Pairwise70 loader. Schema (verified 2026-04-29 against CD000028_pub4):
  Analysis.group, Analysis.number, Analysis.name, Subgroup, Subgroup.number,
  Applicability, Study, Study.year,
  GIV.Mean, GIV.SE,
  Experimental.mean, Experimental.SD, Experimental.cases, Experimental.N,
  Control.mean, Control.SD, Control.cases, Control.N,
  O.E, Variance, Weight, Mean, CI.start, CI.end, Footnotes,
  review_url, review_doi
"""
from pathlib import Path
from .paths import resolve_pairwise70_root


def list_review_ids() -> list[str]:
    """Return sorted Cochrane review IDs (e.g. 'CD000028_pub4') discovered as *_data.rda."""
    root = resolve_pairwise70_root()
    return sorted(p.stem.replace("_data", "") for p in root.glob("*_data.rda"))
```

- [ ] **Step 4: Run, expect pass**

```bash
pytest tests/io/test_pairwise70_loader.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/cora/io/pairwise70_loader.py tests/io/test_pairwise70_loader.py
git commit -m "task4: Pairwise70 loader — list_review_ids"
```

---

### Task 5: Pairwise70 loader — load per-study rows for a review

**Files:**
- Modify: `C:\Projects\cora\src\cora\io\pairwise70_loader.py`
- Modify: `C:\Projects\cora\tests\io\test_pairwise70_loader.py`

- [ ] **Step 1: Append the failing test**

```python
# append to tests/io/test_pairwise70_loader.py
import pandas as pd
from cora.io.pairwise70_loader import load_review

REQUIRED_COLS = {
    "Analysis.group", "Analysis.number", "Analysis.name",
    "Subgroup.number", "Study", "Study.year",
    "Experimental.cases", "Experimental.N",
    "Control.cases", "Control.N",
    "GIV.Mean", "GIV.SE",
    "Experimental.mean", "Experimental.SD",
    "Control.mean", "Control.SD",
}


def test_load_review_returns_dataframe_with_required_cols():
    df = load_review("CD000028_pub4")
    assert isinstance(df, pd.DataFrame)
    missing = REQUIRED_COLS - set(df.columns)
    assert not missing, f"missing columns: {missing}"
    assert len(df) > 0
```

- [ ] **Step 2: Run, expect ImportError on `load_review`**

```bash
pytest tests/io/test_pairwise70_loader.py::test_load_review_returns_dataframe_with_required_cols -v
```

- [ ] **Step 3: Implement**

```python
# append to src/cora/io/pairwise70_loader.py
import pyreadr
import pandas as pd

REQUIRED_COLS = (
    "Analysis.group", "Analysis.number", "Analysis.name",
    "Subgroup.number", "Study", "Study.year",
    "Experimental.cases", "Experimental.N",
    "Control.cases", "Control.N",
    "GIV.Mean", "GIV.SE",
    "Experimental.mean", "Experimental.SD",
    "Control.mean", "Control.SD",
)


def load_review(review_id: str) -> pd.DataFrame:
    """Load one Cochrane review's per-study rows from .rda. Fail closed
    on missing file or schema drift (per lessons.md confident-tone rule)."""
    root = resolve_pairwise70_root()
    path = root / f"{review_id}_data.rda"
    if not path.exists():
        raise FileNotFoundError(f"Pairwise70 review file not found: {path}")
    result = pyreadr.read_r(str(path))
    # pyreadr returns OrderedDict[obj_name, DataFrame]; we expect exactly 1 frame
    frames = list(result.values())
    if len(frames) != 1:
        raise ValueError(f"{review_id}: expected 1 data frame in .rda, got {len(frames)}")
    df = frames[0]
    missing = set(REQUIRED_COLS) - set(df.columns)
    if missing:
        raise KeyError(f"{review_id}: schema drift — missing columns {missing}")
    return df
```

- [ ] **Step 4: Run, expect pass**

```bash
pytest tests/io/test_pairwise70_loader.py -v
```

Expected: `2 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/cora/io/pairwise70_loader.py tests/io/test_pairwise70_loader.py
git commit -m "task5: Pairwise70 loader — load_review with schema-drift fail-closed"
```

---

### Task 6: Scope — is_binary_ma classifier

**Files:**
- Create: `C:\Projects\cora\src\cora\scope.py`
- Create: `C:\Projects\cora\tests\test_scope.py`

**Why:** §4 of spec — primary subset = binary outcomes. Definition: at least 3 studies with non-NA `Experimental.cases/N` and `Control.cases/N`, AND continuous fields (`Experimental.mean/SD`) all-NA across the analysis. Per `lessons.md` "negated-counts silent corruption" — also assert N >= cases per row (basic sanity).

- [ ] **Step 1: Write the failing test**

```python
# C:\Projects\cora\tests\test_scope.py
import numpy as np
import pandas as pd
import pytest
from cora.scope import is_binary_ma, AnalysisKey


def _binary_rows(n=4):
    return pd.DataFrame({
        "Analysis.group": [1]*n, "Analysis.number": [1]*n, "Subgroup.number": [np.nan]*n,
        "Experimental.cases": [10, 12, 8, 15], "Experimental.N": [100]*n,
        "Control.cases": [20, 22, 18, 25], "Control.N": [100]*n,
        "Experimental.mean": [np.nan]*n, "Experimental.SD": [np.nan]*n,
        "Control.mean": [np.nan]*n, "Control.SD": [np.nan]*n,
    })


def _continuous_rows(n=4):
    return pd.DataFrame({
        "Analysis.group": [1]*n, "Analysis.number": [1]*n, "Subgroup.number": [np.nan]*n,
        "Experimental.cases": [np.nan]*n, "Experimental.N": [np.nan]*n,
        "Control.cases": [np.nan]*n, "Control.N": [np.nan]*n,
        "Experimental.mean": [1.1, 1.2, 0.9, 1.0], "Experimental.SD": [0.3]*n,
        "Control.mean": [1.5, 1.4, 1.6, 1.5], "Control.SD": [0.3]*n,
    })


def test_pure_binary_is_binary():
    assert is_binary_ma(_binary_rows()) is True


def test_pure_continuous_is_not_binary():
    assert is_binary_ma(_continuous_rows()) is False


def test_too_few_studies_is_not_binary():
    assert is_binary_ma(_binary_rows(n=2)) is False


def test_count_exceeds_n_is_rejected():
    df = _binary_rows()
    df.loc[0, "Experimental.cases"] = 999  # > N=100
    with pytest.raises(ValueError, match="cases > N"):
        is_binary_ma(df)
```

- [ ] **Step 2: Run, expect ImportError**

```bash
pytest tests/test_scope.py -v
```

- [ ] **Step 3: Implement**

```python
# C:\Projects\cora\src\cora\scope.py
"""Scope filtering for CoRA. §4 of spec.

A Pairwise70 row group is a single MA (one Analysis.group + Analysis.number
+ Subgroup.number triple). is_binary_ma classifies whether the analysis is
binary-outcome-shaped: cases/N populated, mean/SD not.
"""
from dataclasses import dataclass
import pandas as pd

MIN_STUDIES_BINARY = 3


@dataclass(frozen=True)
class AnalysisKey:
    analysis_group: int
    analysis_number: int
    subgroup_number: float  # NaN for overall

    @classmethod
    def from_row(cls, row) -> "AnalysisKey":
        return cls(int(row["Analysis.group"]), int(row["Analysis.number"]),
                   float(row["Subgroup.number"]) if pd.notna(row["Subgroup.number"]) else float("nan"))


def is_binary_ma(rows: pd.DataFrame) -> bool:
    """Return True if `rows` (all from one MA) look binary-shaped.
    Raises ValueError if cases > N (data integrity)."""
    binary_cols = ["Experimental.cases", "Experimental.N", "Control.cases", "Control.N"]
    cont_cols = ["Experimental.mean", "Experimental.SD", "Control.mean", "Control.SD"]
    binary_complete = rows[binary_cols].notna().all(axis=1)
    if binary_complete.sum() < MIN_STUDIES_BINARY:
        return False
    if rows[cont_cols].notna().any().any():
        return False
    bad = rows[binary_complete & ((rows["Experimental.cases"] > rows["Experimental.N"]) |
                                  (rows["Control.cases"] > rows["Control.N"]))]
    if len(bad) > 0:
        raise ValueError(f"cases > N in {len(bad)} row(s); data integrity failure")
    return True
```

- [ ] **Step 4: Run, expect 4 passed**

```bash
pytest tests/test_scope.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/cora/scope.py tests/test_scope.py
git commit -m "task6: scope.is_binary_ma + AnalysisKey + cases<=N integrity check"
```

---

### Task 7: Scope — control-arm baseline-risk SD per MA

**Files:**
- Modify: `C:\Projects\cora\src\cora\scope.py`
- Modify: `C:\Projects\cora\tests\test_scope.py`

- [ ] **Step 1: Append failing test**

```python
# append to tests/test_scope.py
from cora.scope import baseline_risk_sd
import math


def test_baseline_risk_sd_basic():
    df = _binary_rows()
    # control risks: 20/100, 22/100, 18/100, 25/100 = 0.20, 0.22, 0.18, 0.25
    expected_sd = float(np.std([0.20, 0.22, 0.18, 0.25], ddof=1))
    assert math.isclose(baseline_risk_sd(df), expected_sd, abs_tol=1e-9)


def test_baseline_risk_sd_handles_subgroup_split():
    # Same Analysis but two subgroups — caller is responsible for slicing first;
    # baseline_risk_sd treats input as one MA's per-study rows.
    df = _binary_rows()
    df.loc[0:1, "Subgroup.number"] = 1.0
    df.loc[2:3, "Subgroup.number"] = 2.0
    # function must NOT split internally — slicing is the caller's job
    expected_sd = float(np.std([0.20, 0.22, 0.18, 0.25], ddof=1))
    assert math.isclose(baseline_risk_sd(df), expected_sd, abs_tol=1e-9)
```

- [ ] **Step 2: Run, expect ImportError on `baseline_risk_sd`**

```bash
pytest tests/test_scope.py::test_baseline_risk_sd_basic -v
```

- [ ] **Step 3: Implement**

```python
# append to src/cora/scope.py
import numpy as np


def baseline_risk_sd(rows: pd.DataFrame) -> float:
    """Sample SD (ddof=1) of per-study control-arm baseline risk (cases/N).

    Caller must pass rows from one MA. Drops rows missing Control.cases or N.
    Returns NaN if fewer than 2 valid rows.
    """
    valid = rows.dropna(subset=["Control.cases", "Control.N"])
    if len(valid) < 2:
        return float("nan")
    risks = valid["Control.cases"].astype(float) / valid["Control.N"].astype(float)
    return float(np.std(risks, ddof=1))
```

- [ ] **Step 4: Run, expect 6 passed total**

```bash
pytest tests/test_scope.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/cora/scope.py tests/test_scope.py
git commit -m "task7: scope.baseline_risk_sd (sample SD over control cases/N)"
```

---

### Task 8: Scope — split a review into MA slices + scope_baseline.json writer

**Files:**
- Modify: `C:\Projects\cora\src\cora\scope.py`
- Modify: `C:\Projects\cora\tests\test_scope.py`
- Create: `C:\Projects\cora\src\cora\__main__.py` (CLI entry for one-shot scope dump)

**Why:** Per spec §14 preregistration #1: scope must be locked against `scope_baseline.json` before α runs. This task produces that artefact for the primary subset (binary + SD>0.1) and the sensitivity tier (all binary).

- [ ] **Step 1: Append failing test for `iter_ma_slices` and `Scope`**

```python
# append to tests/test_scope.py
from cora.scope import iter_ma_slices, Scope


def test_iter_ma_slices_yields_one_per_unique_key():
    df = _binary_rows()
    df.loc[0:1, "Analysis.number"] = 1
    df.loc[2:3, "Analysis.number"] = 2
    slices = list(iter_ma_slices(df))
    assert len(slices) == 2
    keys = sorted(s.key.analysis_number for s in slices)
    assert keys == [1, 2]


def test_scope_classifies_primary_vs_sensitivity():
    s = Scope(min_baseline_risk_sd=0.1)
    # high SD → primary
    df_hi = _binary_rows()
    df_hi["Control.cases"] = [5, 25, 10, 40]  # risks 0.05, 0.25, 0.10, 0.40 → SD ≈ 0.155
    assert s.classify(df_hi) == "primary"
    # low SD → sensitivity (still binary, just SD≤0.1)
    df_lo = _binary_rows()
    df_lo["Control.cases"] = [20, 21, 19, 22]
    assert s.classify(df_lo) == "sensitivity"
```

- [ ] **Step 2: Run, expect ImportError**

```bash
pytest tests/test_scope.py -v
```

- [ ] **Step 3: Implement**

```python
# append to src/cora/scope.py
from typing import Iterator


@dataclass(frozen=True)
class MaSlice:
    key: AnalysisKey
    rows: pd.DataFrame
    review_id: str = ""


def iter_ma_slices(review_df: pd.DataFrame, review_id: str = "") -> Iterator[MaSlice]:
    grp_cols = ["Analysis.group", "Analysis.number", "Subgroup.number"]
    for keys, rows in review_df.groupby(grp_cols, dropna=False):
        ag, an, sn = keys
        ak = AnalysisKey(int(ag), int(an), float(sn) if pd.notna(sn) else float("nan"))
        yield MaSlice(key=ak, rows=rows.reset_index(drop=True), review_id=review_id)


@dataclass(frozen=True)
class Scope:
    min_baseline_risk_sd: float = 0.1

    def classify(self, rows: pd.DataFrame) -> str:
        """Return 'primary' | 'sensitivity' | 'out'."""
        try:
            if not is_binary_ma(rows):
                return "out"
        except ValueError:
            return "out"
        sd = baseline_risk_sd(rows)
        if pd.isna(sd):
            return "out"
        return "primary" if sd > self.min_baseline_risk_sd else "sensitivity"
```

- [ ] **Step 4: Run all scope tests**

```bash
pytest tests/test_scope.py -v
```

Expected: `8 passed`.

- [ ] **Step 5: CLI entry — write a `scope_baseline.json` driver**

```python
# C:\Projects\cora\src\cora\__main__.py
"""CLI: `python -m cora scope-baseline` writes outputs/scope_baseline.json.

Counts Pairwise70 MAs by scope class. This is the artefact preregistration
locks against (spec §14 #1).
"""
import json
import sys
from pathlib import Path
from .io.pairwise70_loader import list_review_ids, load_review
from .scope import Scope, iter_ma_slices

OUT = Path("outputs/scope_baseline.json")


def main(argv):
    if len(argv) < 2 or argv[1] != "scope-baseline":
        print("usage: python -m cora scope-baseline", file=sys.stderr); sys.exit(2)
    s = Scope(min_baseline_risk_sd=0.1)
    counts = {"primary": 0, "sensitivity": 0, "out": 0}
    review_ids = list_review_ids()
    for rid in review_ids:
        try:
            df = load_review(rid)
        except Exception as e:
            print(f"WARN  {rid}: {e}", file=sys.stderr); continue
        for ma in iter_ma_slices(df, rid):
            counts[s.classify(ma.rows)] += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"reviews_processed": len(review_ids), "ma_counts": counts,
                               "min_baseline_risk_sd": s.min_baseline_risk_sd}, indent=2))
    print(f"OK  wrote {OUT}: {counts}")


if __name__ == "__main__":
    main(sys.argv)
```

- [ ] **Step 6: Run CLI**

```bash
cd C:/Projects/cora && python -m cora scope-baseline
```

Expected (rough): `OK  wrote outputs/scope_baseline.json: {'primary': ~1500, 'sensitivity': ~3000, 'out': ~3000}`. Numbers free to vary; what matters is `primary > 0`.

- [ ] **Step 7: Commit (artefact stays gitignored)**

```bash
git add src/cora/scope.py tests/test_scope.py src/cora/__main__.py
git commit -m "task8: scope split + Scope.classify + scope-baseline CLI driver"
```

---

### Task 9: Tier (i) — pooled risk-difference (DerSimonian-Laird inverse-variance)

**Files:**
- Create: `C:\Projects\cora\src\cora\tier_i.py`
- Create: `C:\Projects\cora\tests\test_tier_i.py`

**Why:** §5 Tier (i) — RD is collapsible; pooled-IV RD recovers the average causal RD without Simpson's-paradox risk. Per `advanced-stats.md`: DL is acceptable for k≥10 but for k<10 use REML — Tier (i) here uses DL because (a) §5 says "pooled risk-difference" matching standard practice and (b) we cross-validate against R `meta::metabin(method='Inverse', sm='RD')` which defaults to DL for τ². The k<10 → REML rule applies elsewhere in CoRA — Tier (i) RD is intentionally a "if you'd done the simple thing" bound.

- [ ] **Step 1: Write failing test**

```python
# C:\Projects\cora\tests\test_tier_i.py
import math
import numpy as np
import pandas as pd
from cora.tier_i import RDPoolResult, pool_rd


def _df(e_c, e_n, c_c, c_n):
    n = len(e_c)
    return pd.DataFrame({
        "Analysis.group": [1]*n, "Analysis.number": [1]*n, "Subgroup.number": [np.nan]*n,
        "Experimental.cases": e_c, "Experimental.N": e_n,
        "Control.cases": c_c, "Control.N": c_n,
        "Experimental.mean": [np.nan]*n, "Experimental.SD": [np.nan]*n,
        "Control.mean": [np.nan]*n, "Control.SD": [np.nan]*n,
    })


def test_pool_rd_returns_dataclass_with_required_fields():
    df = _df([10,12,8,15],[100,100,100,100],[20,22,18,25],[100,100,100,100])
    r = pool_rd(df)
    assert isinstance(r, RDPoolResult)
    assert -1.0 <= r.rd <= 1.0
    assert r.se > 0
    assert r.ci_low < r.rd < r.ci_high
    assert r.k == 4
    assert r.tau2 >= 0


def test_pool_rd_sign_correct_when_treatment_protects():
    # treatment cases lower than control → negative RD (protective)
    df = _df([5,5,5,5],[100,100,100,100],[20,22,18,25],[100,100,100,100])
    r = pool_rd(df)
    assert r.rd < 0
    assert r.ci_high < 0  # CI excludes null, treatment helps
```

- [ ] **Step 2: Run, expect ImportError**

```bash
pytest tests/test_tier_i.py -v
```

- [ ] **Step 3: Implement**

```python
# C:\Projects\cora\src\cora\tier_i.py
"""Tier (i) — pooled risk-difference via DerSimonian-Laird inverse-variance.

Spec §5 lower-bound comparator: RD is collapsible; pooled-IV RD recovers
average causal RD. Cross-validated against R `meta::metabin(sm='RD')`
in Task 11.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class RDPoolResult:
    rd: float
    se: float
    ci_low: float
    ci_high: float
    tau2: float
    q: float
    k: int


def _per_study_rd(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    e_c = rows["Experimental.cases"].astype(float).to_numpy()
    e_n = rows["Experimental.N"].astype(float).to_numpy()
    c_c = rows["Control.cases"].astype(float).to_numpy()
    c_n = rows["Control.N"].astype(float).to_numpy()
    p_e = e_c / e_n
    p_c = c_c / c_n
    rd = p_e - p_c
    var = (p_e * (1 - p_e)) / e_n + (p_c * (1 - p_c)) / c_n
    return rd, var


def pool_rd(rows: pd.DataFrame, alpha: float = 0.05) -> RDPoolResult:
    valid = rows.dropna(subset=["Experimental.cases", "Experimental.N",
                                "Control.cases", "Control.N"])
    rd_i, v_i = _per_study_rd(valid)
    # Drop zero-variance studies (degenerate, would yield infinite weight)
    nz = v_i > 0
    rd_i, v_i = rd_i[nz], v_i[nz]
    k = len(rd_i)
    if k < 2:
        raise ValueError(f"pool_rd needs k>=2 after filtering; got k={k}")
    w_fe = 1.0 / v_i
    rd_fe = float(np.sum(w_fe * rd_i) / np.sum(w_fe))
    q = float(np.sum(w_fe * (rd_i - rd_fe) ** 2))
    df = k - 1
    c = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0
    w_re = 1.0 / (v_i + tau2)
    rd_re = float(np.sum(w_re * rd_i) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))
    z = stats.norm.ppf(1 - alpha / 2)
    return RDPoolResult(
        rd=rd_re, se=se_re,
        ci_low=rd_re - z * se_re, ci_high=rd_re + z * se_re,
        tau2=tau2, q=q, k=k,
    )
```

- [ ] **Step 4: Run, expect 2 passed**

```bash
pytest tests/test_tier_i.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/cora/tier_i.py tests/test_tier_i.py
git commit -m "task9: Tier (i) pooled RD via DerSimonian-Laird inverse-variance"
```

---

### Task 10: Tier (i) — implied OR/RR at population-average baseline risk

**Files:**
- Modify: `C:\Projects\cora\src\cora\tier_i.py`
- Modify: `C:\Projects\cora\tests\test_tier_i.py`

**Why:** Spec §6 flip definitions compare on the OR scale. Tier (i) reports RD natively but must also report an *implied* OR/RR by computing treated-arm risk = baseline + RD at the population-average baseline (mean of per-study control risks). This is the apples-to-apples target for the four flip rungs.

- [ ] **Step 1: Append failing test**

```python
# append to tests/test_tier_i.py
from cora.tier_i import implied_or_at_baseline


def test_implied_or_back_transform_known_case():
    # baseline 0.20, RD = -0.10 → treated 0.10 → OR = (0.10/0.90)/(0.20/0.80) = 0.444…
    o = implied_or_at_baseline(rd=-0.10, baseline_risk=0.20)
    assert math.isclose(o, (0.10/0.90)/(0.20/0.80), rel_tol=1e-9)


def test_implied_or_clamps_treated_into_unit_interval():
    # RD large enough to push p_t out of [0,1] — must clamp, not raise
    o_lo = implied_or_at_baseline(rd=-0.30, baseline_risk=0.20)
    assert o_lo > 0  # clamped to small ε, not zero
    o_hi = implied_or_at_baseline(rd=+0.85, baseline_risk=0.20)
    assert o_hi > 0 and not math.isinf(o_hi)
```

- [ ] **Step 2: Run, expect ImportError**

```bash
pytest tests/test_tier_i.py::test_implied_or_back_transform_known_case -v
```

- [ ] **Step 3: Implement**

```python
# append to src/cora/tier_i.py
_EPS = 1e-10


def implied_or_at_baseline(rd: float, baseline_risk: float) -> float:
    """Convert pooled RD to implied OR at the given baseline risk.

    Per lessons.md "logit(0)/logit(1)" — clamp probabilities into [eps, 1-eps].
    """
    p_c = min(max(baseline_risk, _EPS), 1 - _EPS)
    p_t = min(max(p_c + rd, _EPS), 1 - _EPS)
    return (p_t / (1 - p_t)) / (p_c / (1 - p_c))


def population_baseline_risk(rows: pd.DataFrame) -> float:
    """Mean of per-study control-arm risks."""
    valid = rows.dropna(subset=["Control.cases", "Control.N"])
    return float((valid["Control.cases"].astype(float) / valid["Control.N"].astype(float)).mean())
```

Also extend `RDPoolResult` to expose the implied OR by adding a helper that the caller invokes after pooling:

```python
# in src/cora/tier_i.py — append
def pool_rd_with_or(rows: pd.DataFrame, alpha: float = 0.05) -> tuple[RDPoolResult, float, float, float]:
    """Returns (RDPoolResult, implied_or_at_pop_baseline, implied_or_low, implied_or_high)."""
    r = pool_rd(rows, alpha=alpha)
    p_c = population_baseline_risk(rows)
    return (r,
            implied_or_at_baseline(r.rd, p_c),
            implied_or_at_baseline(r.ci_low, p_c),
            implied_or_at_baseline(r.ci_high, p_c))
```

- [ ] **Step 4: Run, expect 4 passed**

```bash
pytest tests/test_tier_i.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/cora/tier_i.py tests/test_tier_i.py
git commit -m "task10: Tier (i) implied OR back-transform + population baseline helper"
```

---

### Task 11: Tier (i) — R cross-validation against `meta::metabin`

**Files:**
- Create: `C:\Projects\cora\scripts\xvalidate_tier_i.R`
- Create: `C:\Projects\cora\tests\test_tier_i_rxv.py`

**Why:** Per `advanced-stats.md` "RevMan-2025 reproducibility checklist" + `rules.md` "R validation": Tier (i) RD pooling must agree with R `meta::metabin(method='Inverse', sm='RD')` to `tol=1e-6`. This is one of the numerical-baseline witnesses for v0.1.0.

- [ ] **Step 1: Write the R reference script**

```r
# C:\Projects\cora\scripts\xvalidate_tier_i.R
# Usage: Rscript scripts/xvalidate_tier_i.R <input.csv> <output.csv>
# Input cols: e_c, e_n, c_c, c_n (one row per study).
# Output: rd, rd_se, rd_ci_low, rd_ci_high, tau2, q
suppressPackageStartupMessages(library(meta))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
m <- metabin(event.e = d$e_c, n.e = d$e_n, event.c = d$c_c, n.c = d$c_n,
             sm = "RD", method = "Inverse", random = TRUE,
             method.tau = "DL")
out <- data.frame(rd = m$TE.random, rd_se = m$seTE.random,
                  rd_ci_low = m$lower.random, rd_ci_high = m$upper.random,
                  tau2 = m$tau2, q = m$Q)
write.csv(out, args[2], row.names = FALSE)
```

- [ ] **Step 2: Write the failing Python test**

```python
# C:\Projects\cora\tests\test_tier_i_rxv.py
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from cora.tier_i import pool_rd

RSCRIPT = os.environ.get("CORA_RSCRIPT", r"C:\Program Files\R\R-4.5.2\bin\Rscript.exe")
HERE = Path(__file__).resolve().parents[1]
RXV = HERE / "scripts" / "xvalidate_tier_i.R"

requires_r = pytest.mark.requires_r


@requires_r
@pytest.mark.skipif(not Path(RSCRIPT).exists() or not RXV.exists(),
                    reason="Rscript or xvalidate_tier_i.R not available")
def test_python_rd_agrees_with_meta_package_to_1e6():
    rng = np.random.default_rng(42)
    e_n = rng.integers(50, 500, size=8)
    c_n = rng.integers(50, 500, size=8)
    e_c = rng.binomial(e_n, 0.10)
    c_c = rng.binomial(c_n, 0.20)
    df = pd.DataFrame({"e_c": e_c, "e_n": e_n, "c_c": c_c, "c_n": c_n})
    with tempfile.TemporaryDirectory() as td:
        fin = Path(td) / "in.csv"; fout = Path(td) / "out.csv"
        df.to_csv(fin, index=False)
        subprocess.run([RSCRIPT, str(RXV), str(fin), str(fout)], check=True, capture_output=True)
        r = pd.read_csv(fout).iloc[0]
    rows = pd.DataFrame({
        "Analysis.group": [1]*8, "Analysis.number": [1]*8, "Subgroup.number": [np.nan]*8,
        "Experimental.cases": e_c, "Experimental.N": e_n,
        "Control.cases": c_c, "Control.N": c_n,
        "Experimental.mean": [np.nan]*8, "Experimental.SD": [np.nan]*8,
        "Control.mean": [np.nan]*8, "Control.SD": [np.nan]*8,
    })
    py = pool_rd(rows)
    assert math.isclose(py.rd, r["rd"], abs_tol=1e-6)
    assert math.isclose(py.se, r["rd_se"], abs_tol=1e-6)
    assert math.isclose(py.tau2, r["tau2"], abs_tol=1e-6)
```

- [ ] **Step 3: Run; if R is available, expect pass**

```bash
pytest tests/test_tier_i_rxv.py -v -m requires_r
```

Expected: `1 passed` (or `1 skipped` on machines without R — that's OK locally; CI must run with R).

- [ ] **Step 4: Commit**

```bash
git add scripts/xvalidate_tier_i.R tests/test_tier_i_rxv.py
git commit -m "task11: Tier (i) R cross-validation against meta::metabin (tol=1e-6)"
```

---

### Task 12: Tier (ii) — empirical baseline-risk distribution per MA

**Files:**
- Create: `C:\Projects\cora\src\cora\tier_ii.py`
- Create: `C:\Projects\cora\tests\test_tier_ii.py`

**Why:** Spec §5 Tier (ii) PRIMARY — g-formula on empirical baseline-risk distribution. First building block: extract per-study control-arm baseline risks (these become the empirical distribution we marginalise over).

- [ ] **Step 1: Write failing test**

```python
# C:\Projects\cora\tests\test_tier_ii.py
import math
import numpy as np
import pandas as pd
from cora.tier_ii import empirical_baseline_distribution


def _bin(e_c, e_n, c_c, c_n):
    n = len(e_c)
    return pd.DataFrame({
        "Analysis.group": [1]*n, "Analysis.number": [1]*n, "Subgroup.number": [np.nan]*n,
        "Experimental.cases": e_c, "Experimental.N": e_n,
        "Control.cases": c_c, "Control.N": c_n,
        "Experimental.mean": [np.nan]*n, "Experimental.SD": [np.nan]*n,
        "Control.mean": [np.nan]*n, "Control.SD": [np.nan]*n,
    })


def test_empirical_baseline_distribution_returns_per_study_risks():
    df = _bin([5,10,15],[100,100,100],[10,20,30],[100,100,100])
    risks = empirical_baseline_distribution(df)
    assert list(risks) == [0.10, 0.20, 0.30]


def test_empirical_baseline_distribution_drops_invalid_rows():
    df = _bin([5,10,15],[100,100,100],[10,20,30],[100,100,100])
    df.loc[1, "Control.N"] = np.nan
    risks = empirical_baseline_distribution(df)
    assert list(risks) == [0.10, 0.30]
```

- [ ] **Step 2: Run, expect ImportError**

```bash
pytest tests/test_tier_ii.py -v
```

- [ ] **Step 3: Implement**

```python
# C:\Projects\cora\src\cora\tier_ii.py
"""Tier (ii) — g-formula on empirical baseline-risk distribution (PRIMARY).

Spec §5 Tier (ii). For each MA, the empirical baseline-risk distribution is
the per-study control-arm risks. We compute counterfactual treated-arm risks
under each study's observed effect, marginalise over the empirical
distribution, and back-transform to a population-average OR.

This is the comparator that Tier-(i) lower-bounds and Tier-(iii) upper-bounds.
"""
import numpy as np
import pandas as pd


def empirical_baseline_distribution(rows: pd.DataFrame) -> np.ndarray:
    """Return per-study control-arm baseline risks (cases/N), dropping NaN."""
    valid = rows.dropna(subset=["Control.cases", "Control.N"])
    return (valid["Control.cases"].astype(float) / valid["Control.N"].astype(float)).to_numpy()
```

- [ ] **Step 4: Run, expect 2 passed**

```bash
pytest tests/test_tier_ii.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/cora/tier_ii.py tests/test_tier_ii.py
git commit -m "task12: Tier (ii) empirical baseline-risk distribution helper"
```

---

### Task 13: Tier (ii) — per-study log-OR + DL random-effects pooling on log-OR scale

**Files:**
- Modify: `C:\Projects\cora\src\cora\tier_ii.py`
- Modify: `C:\Projects\cora\tests\test_tier_ii.py`

**Why:** Tier (ii) needs a per-study estimated effect to project counterfactual treated-arm risks. We pool `log-OR` (with HKSJ-floor + DL) per `advanced-stats.md` conventions. Per the same file: zero-cell continuity = +0.5 ONLY where ≥1 cell is zero.

- [ ] **Step 1: Append failing test**

```python
# append to tests/test_tier_ii.py
from cora.tier_ii import per_study_log_or, pool_log_or


def test_per_study_log_or_zero_cell_correction_only_when_zero():
    # row with 0 in experimental.cases — should add 0.5 to all four cells
    df = _bin([0, 5], [100, 100], [10, 10], [100, 100])
    lor, var = per_study_log_or(df)
    # row 0 has zero cell → continuity-corrected
    assert not math.isnan(lor[0])
    # row 1 has no zero cells → exact log-OR
    p_e, p_c = 5/100, 10/100
    expected = math.log((p_e/(1-p_e)) / (p_c/(1-p_c)))
    assert math.isclose(lor[1], expected, abs_tol=1e-9)


def test_pool_log_or_basic_dl():
    df = _bin([5,10,15,20],[100,100,100,100],[10,20,30,40],[100,100,100,100])
    p = pool_log_or(df)
    assert p["log_or"] < 0  # treatment lowers risk
    assert p["k"] == 4
    assert p["tau2"] >= 0
```

- [ ] **Step 2: Run, expect ImportError**

```bash
pytest tests/test_tier_ii.py -v
```

- [ ] **Step 3: Implement**

```python
# append to src/cora/tier_ii.py
from scipy import stats


def per_study_log_or(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per-study log-OR + variance. Adds +0.5 to all four cells of a study
    iff any of its four cells is zero (per advanced-stats.md zero-cell rule)."""
    valid = rows.dropna(subset=["Experimental.cases", "Experimental.N",
                                "Control.cases", "Control.N"])
    a = valid["Experimental.cases"].astype(float).to_numpy()
    b = valid["Experimental.N"].astype(float).to_numpy() - a
    c = valid["Control.cases"].astype(float).to_numpy()
    d = valid["Control.N"].astype(float).to_numpy() - c
    has_zero = (a == 0) | (b == 0) | (c == 0) | (d == 0)
    a = np.where(has_zero, a + 0.5, a)
    b = np.where(has_zero, b + 0.5, b)
    c = np.where(has_zero, c + 0.5, c)
    d = np.where(has_zero, d + 0.5, d)
    log_or = np.log((a * d) / (b * c))
    var = 1/a + 1/b + 1/c + 1/d
    return log_or, var


def pool_log_or(rows: pd.DataFrame, alpha: float = 0.05) -> dict:
    lor, v = per_study_log_or(rows)
    nz = v > 0
    lor, v = lor[nz], v[nz]
    k = len(lor)
    if k < 2:
        raise ValueError(f"pool_log_or needs k>=2; got k={k}")
    w_fe = 1.0 / v
    fe = float(np.sum(w_fe * lor) / np.sum(w_fe))
    q = float(np.sum(w_fe * (lor - fe) ** 2))
    df_ = k - 1
    c_ = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (q - df_) / c_) if c_ > 0 else 0.0
    w_re = 1.0 / (v + tau2)
    re = float(np.sum(w_re * lor) / np.sum(w_re))
    se = float(np.sqrt(1.0 / np.sum(w_re)))
    z = stats.norm.ppf(1 - alpha / 2)
    return {"log_or": re, "se": se, "ci_low": re - z*se, "ci_high": re + z*se,
            "tau2": tau2, "q": q, "k": k}
```

- [ ] **Step 4: Run, expect 4 passed**

```bash
pytest tests/test_tier_ii.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/cora/tier_ii.py tests/test_tier_ii.py
git commit -m "task13: Tier (ii) per-study log-OR + DL pooling (+0.5 only-if-zero rule)"
```

---

### Task 14: Tier (ii) — g-formula marginal OR via empirical-baseline g-computation

**Files:**
- Modify: `C:\Projects\cora\src\cora\tier_ii.py`
- Modify: `C:\Projects\cora\tests\test_tier_ii.py`

**Why:** Spec §5 Tier (ii) PRIMARY mechanism. For pooled log-OR `θ̂` and empirical baseline-risk distribution `{p_c^(s)}_{s=1..k}`, compute per-baseline counterfactual treated risk `p_t^(s) = expit(logit(p_c^(s)) + θ̂)`, marginalise both arms over the empirical distribution, and back-transform to a marginal OR. This is the comparator the headline flip rate is computed against.

- [ ] **Step 1: Append failing test**

```python
# append to tests/test_tier_ii.py
from cora.tier_ii import gformula_marginal_or


def test_gformula_marginal_or_basic():
    df = _bin([5,10,15,20],[100,100,100,100],[10,20,30,40],[100,100,100,100])
    res = gformula_marginal_or(df)
    assert res["marginal_or"] < 1.0  # treatment helps
    assert 0 < res["marginal_p_c"] < 1
    assert 0 < res["marginal_p_t"] < 1
    assert res["log_or_pooled"] < 0


def test_gformula_marginal_or_recovers_per_study_or_when_baseline_uniform():
    # All studies share baseline risk → marginal OR should equal exp(pooled log_or)
    df = _bin([5,5,5,5],[100,100,100,100],[10,10,10,10],[100,100,100,100])
    res = gformula_marginal_or(df)
    # All studies share OR = (5/95)/(10/90) = 0.4737
    expected_or = (5/95) / (10/90)
    assert math.isclose(res["marginal_or"], expected_or, rel_tol=1e-3)
```

- [ ] **Step 2: Run, expect ImportError**

```bash
pytest tests/test_tier_ii.py -v
```

- [ ] **Step 3: Implement**

```python
# append to src/cora/tier_ii.py
def _expit(x): return 1.0 / (1.0 + np.exp(-x))
def _logit(p):
    p = np.clip(p, 1e-10, 1 - 1e-10)
    return np.log(p / (1 - p))


def gformula_marginal_or(rows: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Tier (ii) primary: marginal OR via g-formula on empirical baseline-risk dist.

    Steps:
      1. Pool log-OR across studies (DL-RE).
      2. Empirical baseline distribution = per-study control risks p_c^(s).
      3. Counterfactual treated risk per study: p_t^(s) = expit(logit(p_c^(s)) + θ̂).
      4. Marginal risks = means over the empirical distribution.
      5. Back-transform: OR = (p_t / (1-p_t)) / (p_c / (1-p_c)).

    CI on the marginal OR is added in Task 15 (parametric bootstrap).
    """
    pooled = pool_log_or(rows, alpha=alpha)
    pcs = empirical_baseline_distribution(rows)
    if len(pcs) == 0:
        raise ValueError("no valid baseline-risk rows")
    pts = _expit(_logit(pcs) + pooled["log_or"])
    p_c_bar = float(np.mean(pcs))
    p_t_bar = float(np.mean(pts))
    or_marg = (p_t_bar / (1 - p_t_bar)) / (p_c_bar / (1 - p_c_bar))
    return {
        "marginal_or": float(or_marg),
        "marginal_p_c": p_c_bar,
        "marginal_p_t": p_t_bar,
        "log_or_pooled": pooled["log_or"],
        "log_or_se": pooled["se"],
        "tau2": pooled["tau2"],
        "k": pooled["k"],
    }
```

- [ ] **Step 4: Run, expect 4 passed**

```bash
pytest tests/test_tier_ii.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/cora/tier_ii.py tests/test_tier_ii.py
git commit -m "task14: Tier (ii) g-formula marginal OR over empirical baseline dist"
```

---

### Task 15: Tier (ii) — parametric bootstrap CI on the marginal OR

**Files:**
- Modify: `C:\Projects\cora\src\cora\tier_ii.py`
- Modify: `C:\Projects\cora\tests\test_tier_ii.py`

**Why:** §6 flip rungs (b) decision flip and (c) CI non-overlap require a 95% CI on the marginal OR. Bootstrap procedure: draw `θ̂*` from N(`θ̂`, SE²); resample baseline distribution with replacement; recompute marginal OR; take 2.5/97.5 percentiles. Seeded PRNG (`np.random.default_rng(seed)`) for reproducibility per `rules.md` Monte Carlo rules.

- [ ] **Step 1: Append failing test**

```python
# append to tests/test_tier_ii.py
from cora.tier_ii import gformula_marginal_or_with_ci


def test_bootstrap_ci_brackets_point_and_is_seed_stable():
    df = _bin([5,10,15,20],[100,100,100,100],[10,20,30,40],[100,100,100,100])
    a = gformula_marginal_or_with_ci(df, n_boot=2000, seed=42)
    b = gformula_marginal_or_with_ci(df, n_boot=2000, seed=42)
    assert a["ci_low"] < a["marginal_or"] < a["ci_high"]
    assert math.isclose(a["ci_low"], b["ci_low"], abs_tol=1e-12)
    assert math.isclose(a["ci_high"], b["ci_high"], abs_tol=1e-12)
```

- [ ] **Step 2: Run, expect ImportError**

```bash
pytest tests/test_tier_ii.py -v
```

- [ ] **Step 3: Implement**

```python
# append to src/cora/tier_ii.py
def gformula_marginal_or_with_ci(rows: pd.DataFrame, n_boot: int = 2000,
                                  seed: int = 42, alpha: float = 0.05) -> dict:
    base = gformula_marginal_or(rows, alpha=alpha)
    pcs = empirical_baseline_distribution(rows)
    rng = np.random.default_rng(seed)
    theta_draws = rng.normal(base["log_or_pooled"], base["log_or_se"], size=n_boot)
    boot_or = np.empty(n_boot, dtype=float)
    n = len(pcs)
    for i in range(n_boot):
        pcs_resample = rng.choice(pcs, size=n, replace=True)
        pts = _expit(_logit(pcs_resample) + theta_draws[i])
        p_c_bar = float(np.mean(pcs_resample))
        p_t_bar = float(np.mean(pts))
        boot_or[i] = (p_t_bar / (1 - p_t_bar)) / (p_c_bar / (1 - p_c_bar))
    lo = float(np.percentile(boot_or, 100 * (alpha / 2)))
    hi = float(np.percentile(boot_or, 100 * (1 - alpha / 2)))
    return {**base, "ci_low": lo, "ci_high": hi, "n_boot": n_boot, "seed": seed}
```

- [ ] **Step 4: Run, expect 5 passed**

```bash
pytest tests/test_tier_ii.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/cora/tier_ii.py tests/test_tier_ii.py
git commit -m "task15: Tier (ii) parametric bootstrap CI on marginal OR (seeded)"
```

---

### Task 16: Tier (iii) skeleton — null-by-default + per-MA flag

**Files:**
- Create: `C:\Projects\cora\src\cora\tier_iii.py`
- Create: `C:\Projects\cora\tests\test_tier_iii.py`

**Why:** Spec §5 Tier (iii) is full-fat-IHME-mapped *only in Plan 2*. Plan 1 ships a thin module with the right interface so atlas.csv schema is stable: returns `{transportable_or: None, mapping_flag: 'unmapped'}` for every MA. Plan 2 will populate the IHME mapping table and replace `None` with real numbers — without changing the schema.

- [ ] **Step 1: Write failing test**

```python
# C:\Projects\cora\tests\test_tier_iii.py
import pandas as pd
from cora.tier_iii import transportable_target_or
from cora.scope import AnalysisKey


def test_tier_iii_returns_unmapped_for_unknown_review():
    res = transportable_target_or(review_id="CD000028_pub4",
                                   key=AnalysisKey(1, 1, float("nan")))
    assert res["transportable_or"] is None
    assert res["transportable_or_low"] is None
    assert res["transportable_or_high"] is None
    assert res["mapping_flag"] == "unmapped"
    assert "ihme_condition" in res
```

- [ ] **Step 2: Run, expect ImportError**

```bash
pytest tests/test_tier_iii.py -v
```

- [ ] **Step 3: Implement skeleton**

```python
# C:\Projects\cora\src\cora\tier_iii.py
"""Tier (iii) — transportable target-population ATE.

Spec §5 upper-bound comparator. Plan 1 ships this as a SKELETON: every MA
returns `mapping_flag='unmapped'` and `transportable_or=None`. Plan 2 wires
the IHME baseline-risk lookup table at D:/Projects/ihme-data-lakehouse and
replaces None with real numbers without changing the return schema.
"""
from .scope import AnalysisKey


def transportable_target_or(review_id: str, key: AnalysisKey) -> dict:
    """Return Tier-(iii) result for (review, MA-key). Plan-1 returns null
    transport with `mapping_flag='unmapped'` for every input — by design."""
    return {
        "transportable_or": None,
        "transportable_or_low": None,
        "transportable_or_high": None,
        "mapping_flag": "unmapped",  # Plan-2 replaces with 'mapped'|'ambiguous'|'unmapped'
        "ihme_condition": None,
    }
```

- [ ] **Step 4: Run, expect 1 passed**

```bash
pytest tests/test_tier_iii.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/cora/tier_iii.py tests/test_tier_iii.py
git commit -m "task16: Tier (iii) skeleton — null-by-default with stable schema for Plan 2"
```

---

### Task 17: Flips — sign flip rung (a)

**Files:**
- Create: `C:\Projects\cora\src\cora\flips.py`
- Create: `C:\Projects\cora\tests\test_flips.py`

**Why:** Spec §6 — sign flip is "lead shock": pooled-IV point estimate and Tier-(ii) causal point estimate point in opposite directions. Direction = `OR < 1` (treatment helps) vs `OR > 1` (treatment harms).

- [ ] **Step 1: Write failing test**

```python
# C:\Projects\cora\tests\test_flips.py
from cora.flips import sign_flip


def test_sign_flip_when_directions_opposite():
    assert sign_flip(pooled_or=0.7, causal_or=1.2) is True
    assert sign_flip(pooled_or=1.5, causal_or=0.8) is True


def test_no_sign_flip_when_same_side_of_one():
    assert sign_flip(pooled_or=0.7, causal_or=0.9) is False
    assert sign_flip(pooled_or=1.3, causal_or=1.1) is False


def test_sign_flip_at_exact_one_is_false():
    # exactly OR=1.0 is "no effect"; treat as no flip vs anything
    assert sign_flip(pooled_or=1.0, causal_or=0.7) is False
    assert sign_flip(pooled_or=1.2, causal_or=1.0) is False
```

- [ ] **Step 2: Run, expect ImportError**

```bash
pytest tests/test_flips.py -v
```

- [ ] **Step 3: Implement**

```python
# C:\Projects\cora\src\cora\flips.py
"""Four-rung 'causally misleading' hierarchy. Spec §6.

(a) sign flip:        pooled-IV OR and causal OR on opposite sides of 1.0
(b) decision flip:    pooled-IV CI crosses null XOR causal CI crosses null
(c) CI non-overlap:   either point estimate falls outside the other's CI
(d) magnitude diverg: |log(pooled) - log(causal)| > threshold (default 0.10)

All four are computed per MA; (b) is the abstract headline.
"""


def sign_flip(pooled_or: float, causal_or: float) -> bool:
    if pooled_or == 1.0 or causal_or == 1.0:
        return False
    return (pooled_or - 1.0) * (causal_or - 1.0) < 0
```

- [ ] **Step 4: Run, expect 5 passed**

```bash
pytest tests/test_flips.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/cora/flips.py tests/test_flips.py
git commit -m "task17: flips.sign_flip — rung (a) lead-shock"
```

---

### Task 18: Flips — decision flip rung (b) [PRIMARY HEADLINE]

**Files:**
- Modify: `C:\Projects\cora\src\cora\flips.py`
- Modify: `C:\Projects\cora\tests\test_flips.py`

**Why:** Spec §6 — decision flip is the abstract headline number. Pooled-IV 95% CI crosses null (i.e., includes 1.0 on OR scale) and causal CI does not, OR vice versa. A CI "crosses null" when `ci_low < 1.0 < ci_high`.

- [ ] **Step 1: Append failing test**

```python
# append to tests/test_flips.py
from cora.flips import decision_flip


def test_decision_flip_pooled_crosses_null_causal_does_not():
    assert decision_flip(pooled_low=0.7, pooled_high=1.2,
                         causal_low=0.5, causal_high=0.85) is True


def test_decision_flip_causal_crosses_null_pooled_does_not():
    assert decision_flip(pooled_low=1.05, pooled_high=1.30,
                         causal_low=0.85, causal_high=1.20) is True


def test_no_decision_flip_both_cross_or_neither_crosses():
    # both cross
    assert decision_flip(0.8, 1.2, 0.7, 1.3) is False
    # neither crosses (and same side)
    assert decision_flip(0.5, 0.9, 0.6, 0.85) is False
```

- [ ] **Step 2: Run, expect ImportError**

```bash
pytest tests/test_flips.py -v
```

- [ ] **Step 3: Implement**

```python
# append to src/cora/flips.py
def _crosses_null_or(low: float, high: float) -> bool:
    return low < 1.0 < high


def decision_flip(pooled_low: float, pooled_high: float,
                  causal_low: float, causal_high: float) -> bool:
    """Rung (b) — XOR on whether each CI crosses null."""
    return _crosses_null_or(pooled_low, pooled_high) != _crosses_null_or(causal_low, causal_high)
```

- [ ] **Step 4: Run, expect 8 passed**

```bash
pytest tests/test_flips.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/cora/flips.py tests/test_flips.py
git commit -m "task18: flips.decision_flip — rung (b) PRIMARY HEADLINE"
```

---

### Task 19: Flips — CI non-overlap (c) + magnitude divergence (d)

**Files:**
- Modify: `C:\Projects\cora\src\cora\flips.py`
- Modify: `C:\Projects\cora\tests\test_flips.py`

**Why:** Spec §6 rungs (c) and (d). (c) = either point estimate is outside the other's CI. (d) = `|log(pooled) − log(causal)| > 0.10`.

- [ ] **Step 1: Append failing test**

```python
# append to tests/test_flips.py
from cora.flips import ci_non_overlap, magnitude_divergence
import math


def test_ci_non_overlap_pooled_outside_causal_ci():
    assert ci_non_overlap(pooled_or=0.5, pooled_low=0.4, pooled_high=0.6,
                          causal_or=0.8, causal_low=0.7, causal_high=0.9) is True


def test_ci_overlap_when_each_point_inside_other_ci():
    assert ci_non_overlap(pooled_or=0.7, pooled_low=0.5, pooled_high=0.9,
                          causal_or=0.8, causal_low=0.6, causal_high=1.0) is False


def test_magnitude_divergence_above_threshold():
    # log(0.5) - log(0.6) ≈ -0.182 → |..| = 0.182 > 0.10
    assert magnitude_divergence(pooled_or=0.5, causal_or=0.6, threshold=0.10) is True


def test_magnitude_divergence_below_threshold():
    # log(0.7) - log(0.72) ≈ 0.028 → < 0.10
    assert magnitude_divergence(pooled_or=0.7, causal_or=0.72, threshold=0.10) is False
```

- [ ] **Step 2: Run, expect ImportError**

```bash
pytest tests/test_flips.py -v
```

- [ ] **Step 3: Implement**

```python
# append to src/cora/flips.py
import math


def ci_non_overlap(pooled_or: float, pooled_low: float, pooled_high: float,
                   causal_or: float, causal_low: float, causal_high: float) -> bool:
    """Rung (c): either point estimate falls outside the other's 95% CI."""
    pooled_outside_causal = (pooled_or < causal_low) or (pooled_or > causal_high)
    causal_outside_pooled = (causal_or < pooled_low) or (causal_or > pooled_high)
    return pooled_outside_causal or causal_outside_pooled


def magnitude_divergence(pooled_or: float, causal_or: float, threshold: float = 0.10) -> bool:
    """Rung (d): absolute log-OR difference exceeds threshold (default 0.10)."""
    return abs(math.log(pooled_or) - math.log(causal_or)) > threshold
```

- [ ] **Step 4: Run, expect 12 passed**

```bash
pytest tests/test_flips.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/cora/flips.py tests/test_flips.py
git commit -m "task19: flips.ci_non_overlap (c) + flips.magnitude_divergence (d)"
```

---

### Task 20: Flips — `compute_flips` aggregator that returns all four rungs as a dict

**Files:**
- Modify: `C:\Projects\cora\src\cora\flips.py`
- Modify: `C:\Projects\cora\tests\test_flips.py`

**Why:** atlas.csv writer (Task 22) needs one call that returns the four boolean rungs. Per `lessons.md` "Field-name contract tests between modules" — this is the boundary between `flips` and the atlas writer; lock the field names now.

- [ ] **Step 1: Append failing test**

```python
# append to tests/test_flips.py
from cora.flips import compute_flips, FlipResult


def test_compute_flips_returns_all_four_rungs_with_locked_keys():
    r = compute_flips(
        pooled_or=0.7, pooled_low=0.55, pooled_high=0.95,
        causal_or=1.05, causal_low=0.85, causal_high=1.30,
    )
    assert isinstance(r, FlipResult)
    # Field-name contract: these four keys MUST exist
    assert set(r.__dataclass_fields__.keys()) >= {
        "sign_flip", "decision_flip", "ci_non_overlap", "magnitude_divergence"
    }
    # This particular case: pooled OR < 1, causal OR > 1 → sign flip
    assert r.sign_flip is True
    # Pooled CI does NOT cross null (0.55–0.95); causal CI DOES (0.85–1.30) → decision flip
    assert r.decision_flip is True
```

- [ ] **Step 2: Run, expect ImportError**

```bash
pytest tests/test_flips.py -v
```

- [ ] **Step 3: Implement**

```python
# append to src/cora/flips.py
from dataclasses import dataclass


@dataclass(frozen=True)
class FlipResult:
    sign_flip: bool
    decision_flip: bool
    ci_non_overlap: bool
    magnitude_divergence: bool


def compute_flips(pooled_or: float, pooled_low: float, pooled_high: float,
                  causal_or: float, causal_low: float, causal_high: float,
                  magnitude_threshold: float = 0.10) -> FlipResult:
    return FlipResult(
        sign_flip=sign_flip(pooled_or, causal_or),
        decision_flip=decision_flip(pooled_low, pooled_high, causal_low, causal_high),
        ci_non_overlap=ci_non_overlap(pooled_or, pooled_low, pooled_high,
                                       causal_or, causal_low, causal_high),
        magnitude_divergence=magnitude_divergence(pooled_or, causal_or, magnitude_threshold),
    )
```

- [ ] **Step 4: Run, expect 13 passed**

```bash
pytest tests/test_flips.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/cora/flips.py tests/test_flips.py
git commit -m "task20: flips.compute_flips aggregator + FlipResult contract"
```

---

### Task 21: Atlas row schema + per-MA `analyze_ma` orchestrator

**Files:**
- Create: `C:\Projects\cora\src\cora\atlas.py`
- Create: `C:\Projects\cora\tests\test_atlas.py`

**Why:** Single function that takes a `MaSlice` and returns one atlas-csv row dict, locking the schema. Every downstream component (Plan 2 validation, Plan 3 dashboard) reads this schema.

- [ ] **Step 1: Write failing test**

```python
# C:\Projects\cora\tests\test_atlas.py
import numpy as np
import pandas as pd
from cora.atlas import analyze_ma, ATLAS_COLUMNS
from cora.scope import AnalysisKey, MaSlice


def _bin_slice(e_c, e_n, c_c, c_n, review_id="CDTEST_pub1", ag=1, an=1):
    n = len(e_c)
    rows = pd.DataFrame({
        "Analysis.group": [ag]*n, "Analysis.number": [an]*n, "Subgroup.number": [np.nan]*n,
        "Experimental.cases": e_c, "Experimental.N": e_n,
        "Control.cases": c_c, "Control.N": c_n,
        "Experimental.mean": [np.nan]*n, "Experimental.SD": [np.nan]*n,
        "Control.mean": [np.nan]*n, "Control.SD": [np.nan]*n,
    })
    return MaSlice(key=AnalysisKey(ag, an, float("nan")), rows=rows, review_id=review_id)


def test_analyze_ma_returns_dict_with_locked_columns():
    s = _bin_slice([5,10,15,20],[100,100,100,100],[10,20,30,40],[100,100,100,100])
    row = analyze_ma(s, scope_class="primary")
    assert set(row.keys()) == set(ATLAS_COLUMNS)


def test_analyze_ma_populates_all_three_tiers_and_four_flips():
    s = _bin_slice([5,10,15,20],[100,100,100,100],[10,20,30,40],[100,100,100,100])
    row = analyze_ma(s, scope_class="primary")
    assert row["tier_i_implied_or"] is not None
    assert row["tier_ii_marginal_or"] is not None
    assert row["tier_iii_transportable_or"] is None  # Plan-1 skeleton
    assert isinstance(row["sign_flip"], bool)
    assert isinstance(row["decision_flip"], bool)
    assert isinstance(row["ci_non_overlap"], bool)
    assert isinstance(row["magnitude_divergence"], bool)
```

- [ ] **Step 2: Run, expect ImportError**

```bash
pytest tests/test_atlas.py -v
```

- [ ] **Step 3: Implement**

```python
# C:\Projects\cora\src\cora\atlas.py
"""Atlas — orchestrator that turns one MaSlice into one atlas.csv row.

The schema is FROZEN here. Downstream consumers (Plan 2 validation,
Plan 3 dashboard) depend on these column names. Any addition is a v1.x
schema change; any removal/rename is a v2.x breaking change.
"""
from .scope import MaSlice, baseline_risk_sd
from .tier_i import pool_rd_with_or
from .tier_ii import gformula_marginal_or_with_ci
from .tier_iii import transportable_target_or
from .flips import compute_flips


ATLAS_COLUMNS = (
    "review_id", "analysis_group", "analysis_number", "subgroup_number",
    "scope_class", "k", "baseline_risk_sd",
    # Tier (i)
    "tier_i_rd", "tier_i_rd_se", "tier_i_rd_ci_low", "tier_i_rd_ci_high",
    "tier_i_implied_or", "tier_i_implied_or_low", "tier_i_implied_or_high",
    "tier_i_tau2",
    # Tier (ii) PRIMARY
    "tier_ii_marginal_or", "tier_ii_marginal_or_low", "tier_ii_marginal_or_high",
    "tier_ii_log_or_pooled", "tier_ii_log_or_se", "tier_ii_tau2",
    # Tier (iii) SKELETON in Plan 1
    "tier_iii_transportable_or", "tier_iii_transportable_or_low",
    "tier_iii_transportable_or_high", "tier_iii_mapping_flag", "tier_iii_ihme_condition",
    # Flips (Tier-(ii) vs pooled-IV from per-study log-OR pool inside Tier ii)
    "pooled_iv_or", "pooled_iv_or_low", "pooled_iv_or_high",
    "sign_flip", "decision_flip", "ci_non_overlap", "magnitude_divergence",
)


def _exp_pool(log_or: float, log_or_se: float) -> tuple[float, float, float]:
    import math
    z = 1.959963984540054  # Φ^{-1}(0.975)
    return (math.exp(log_or),
            math.exp(log_or - z * log_or_se),
            math.exp(log_or + z * log_or_se))


def analyze_ma(ma: MaSlice, scope_class: str, n_boot: int = 2000, seed: int = 42) -> dict:
    rows = ma.rows
    sd = baseline_risk_sd(rows)
    tier1, t1_or, t1_or_lo, t1_or_hi = pool_rd_with_or(rows)
    tier2 = gformula_marginal_or_with_ci(rows, n_boot=n_boot, seed=seed)
    tier3 = transportable_target_or(ma.review_id, ma.key)
    pooled_or, pooled_or_lo, pooled_or_hi = _exp_pool(tier2["log_or_pooled"], tier2["log_or_se"])
    flips = compute_flips(
        pooled_or=pooled_or, pooled_low=pooled_or_lo, pooled_high=pooled_or_hi,
        causal_or=tier2["marginal_or"],
        causal_low=tier2["ci_low"], causal_high=tier2["ci_high"],
    )
    return {
        "review_id": ma.review_id,
        "analysis_group": ma.key.analysis_group,
        "analysis_number": ma.key.analysis_number,
        "subgroup_number": ma.key.subgroup_number,
        "scope_class": scope_class, "k": tier1.k, "baseline_risk_sd": sd,
        "tier_i_rd": tier1.rd, "tier_i_rd_se": tier1.se,
        "tier_i_rd_ci_low": tier1.ci_low, "tier_i_rd_ci_high": tier1.ci_high,
        "tier_i_implied_or": t1_or,
        "tier_i_implied_or_low": t1_or_lo, "tier_i_implied_or_high": t1_or_hi,
        "tier_i_tau2": tier1.tau2,
        "tier_ii_marginal_or": tier2["marginal_or"],
        "tier_ii_marginal_or_low": tier2["ci_low"], "tier_ii_marginal_or_high": tier2["ci_high"],
        "tier_ii_log_or_pooled": tier2["log_or_pooled"],
        "tier_ii_log_or_se": tier2["log_or_se"], "tier_ii_tau2": tier2["tau2"],
        "tier_iii_transportable_or": tier3["transportable_or"],
        "tier_iii_transportable_or_low": tier3["transportable_or_low"],
        "tier_iii_transportable_or_high": tier3["transportable_or_high"],
        "tier_iii_mapping_flag": tier3["mapping_flag"],
        "tier_iii_ihme_condition": tier3["ihme_condition"],
        "pooled_iv_or": pooled_or, "pooled_iv_or_low": pooled_or_lo, "pooled_iv_or_high": pooled_or_hi,
        "sign_flip": flips.sign_flip, "decision_flip": flips.decision_flip,
        "ci_non_overlap": flips.ci_non_overlap, "magnitude_divergence": flips.magnitude_divergence,
    }
```

- [ ] **Step 4: Run, expect 2 passed**

```bash
pytest tests/test_atlas.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/cora/atlas.py tests/test_atlas.py
git commit -m "task21: atlas.analyze_ma + ATLAS_COLUMNS schema lock"
```

---

### Task 22: Atlas writer + CLI driver `python -m cora build-atlas`

**Files:**
- Modify: `C:\Projects\cora\src\cora\__main__.py`
- Create: `C:\Projects\cora\src\cora\atlas_writer.py`
- Create: `C:\Projects\cora\tests\test_atlas_writer.py`

**Why:** Iterate over Pairwise70, classify each MA, run `analyze_ma` on primary + sensitivity, append to `outputs/atlas.csv`. Per `lessons.md` "Idempotent edits" — writer is idempotent: same inputs → same `atlas.csv` bit-for-bit (deterministic, alphabetical row order on `(review_id, analysis_group, analysis_number, subgroup_number)`).

- [ ] **Step 1: Write failing test**

```python
# C:\Projects\cora\tests\test_atlas_writer.py
import csv
from pathlib import Path
import numpy as np
import pandas as pd
from cora.atlas_writer import write_atlas_rows
from cora.atlas import ATLAS_COLUMNS


def test_write_atlas_rows_writes_locked_header_and_sorts():
    rows = [
        {**{c: None for c in ATLAS_COLUMNS},
         "review_id": "CD000200_pub1", "analysis_group": 1,
         "analysis_number": 2, "subgroup_number": float("nan"),
         "k": 4, "baseline_risk_sd": 0.15, "scope_class": "primary",
         "sign_flip": False, "decision_flip": True,
         "ci_non_overlap": False, "magnitude_divergence": True},
        {**{c: None for c in ATLAS_COLUMNS},
         "review_id": "CD000028_pub4", "analysis_group": 1,
         "analysis_number": 1, "subgroup_number": float("nan"),
         "k": 3, "baseline_risk_sd": 0.08, "scope_class": "sensitivity",
         "sign_flip": False, "decision_flip": False,
         "ci_non_overlap": False, "magnitude_divergence": False},
    ]
    out = Path("outputs/atlas_test.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_atlas_rows(rows, out)
    df = pd.read_csv(out)
    assert list(df.columns) == list(ATLAS_COLUMNS)
    # CD000028 should sort before CD000200 (lexicographic on review_id)
    assert df.iloc[0]["review_id"] == "CD000028_pub4"
    assert df.iloc[1]["review_id"] == "CD000200_pub1"
    out.unlink()
```

- [ ] **Step 2: Run, expect ImportError**

```bash
pytest tests/test_atlas_writer.py -v
```

- [ ] **Step 3: Implement writer**

```python
# C:\Projects\cora\src\cora\atlas_writer.py
"""Deterministic CSV writer for atlas.csv."""
import csv
from pathlib import Path
from .atlas import ATLAS_COLUMNS


def write_atlas_rows(rows: list[dict], path: Path) -> None:
    sorted_rows = sorted(rows, key=lambda r: (
        r["review_id"], r["analysis_group"], r["analysis_number"],
        # NaN-safe subgroup ordering
        float("inf") if r["subgroup_number"] != r["subgroup_number"] else r["subgroup_number"],
    ))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ATLAS_COLUMNS), extrasaction="raise")
        w.writeheader()
        for r in sorted_rows:
            w.writerow(r)
```

- [ ] **Step 4: Extend the CLI to drive a full atlas build**

```python
# replace src/cora/__main__.py
"""CLI for CoRA. Subcommands:
  scope-baseline   Write outputs/scope_baseline.json (Task 8 output).
  build-atlas      Write outputs/atlas.csv (Task 22 output).
"""
import json
import sys
from pathlib import Path
from .io.pairwise70_loader import list_review_ids, load_review
from .scope import Scope, iter_ma_slices
from .atlas import analyze_ma
from .atlas_writer import write_atlas_rows

OUT_DIR = Path("outputs")


def _scope_baseline():
    s = Scope(min_baseline_risk_sd=0.1)
    counts = {"primary": 0, "sensitivity": 0, "out": 0}
    review_ids = list_review_ids()
    for rid in review_ids:
        try:
            df = load_review(rid)
        except Exception as e:
            print(f"WARN  {rid}: {e}", file=sys.stderr); continue
        for ma in iter_ma_slices(df, rid):
            counts[s.classify(ma.rows)] += 1
    out = OUT_DIR / "scope_baseline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"reviews_processed": len(review_ids),
                               "ma_counts": counts,
                               "min_baseline_risk_sd": s.min_baseline_risk_sd}, indent=2))
    print(f"OK  wrote {out}: {counts}")


def _build_atlas(limit_reviews: int | None = None):
    s = Scope(min_baseline_risk_sd=0.1)
    review_ids = list_review_ids()
    if limit_reviews:
        review_ids = review_ids[:limit_reviews]
    rows = []
    for i, rid in enumerate(review_ids):
        try:
            df = load_review(rid)
        except Exception as e:
            print(f"WARN  {rid}: {e}", file=sys.stderr); continue
        for ma in iter_ma_slices(df, rid):
            cls = s.classify(ma.rows)
            if cls == "out":
                continue
            try:
                rows.append(analyze_ma(ma, scope_class=cls))
            except Exception as e:
                print(f"WARN  {rid} {ma.key}: {e}", file=sys.stderr)
        if (i+1) % 25 == 0:
            print(f"…  {i+1}/{len(review_ids)} reviews processed; rows so far: {len(rows)}")
    out = OUT_DIR / "atlas.csv"
    write_atlas_rows(rows, out)
    print(f"OK  wrote {out}: {len(rows)} rows")


def main(argv):
    if len(argv) < 2:
        print("usage: python -m cora <scope-baseline|build-atlas> [--limit N]", file=sys.stderr); sys.exit(2)
    cmd = argv[1]
    if cmd == "scope-baseline":
        _scope_baseline()
    elif cmd == "build-atlas":
        limit = None
        if "--limit" in argv:
            limit = int(argv[argv.index("--limit") + 1])
        _build_atlas(limit_reviews=limit)
    else:
        print(f"unknown subcommand: {cmd}", file=sys.stderr); sys.exit(2)


if __name__ == "__main__":
    main(sys.argv)
```

- [ ] **Step 5: Run unit test, expect 1 passed**

```bash
pytest tests/test_atlas_writer.py -v
```

- [ ] **Step 6: Smoke-run CLI on a limited subset (5 reviews)**

```bash
cd C:/Projects/cora && python -m cora build-atlas --limit 5
```

Expected: `OK  wrote outputs/atlas.csv: <n> rows` for some `n > 0`. atlas.csv stays gitignored.

- [ ] **Step 7: Commit**

```bash
git add src/cora/atlas_writer.py src/cora/__main__.py tests/test_atlas_writer.py
git commit -m "task22: atlas_writer + build-atlas CLI (deterministic sort)"
```

---

### Task 23: Pick 10 numerical-baseline witness MAs (5 expected-flip + 5 expected-stable)

**Files:**
- Create: `C:\Projects\cora\tests\fixtures\baseline_selection.md`
- Create: `C:\Projects\cora\scripts\propose_baseline_10.py`

**Why:** Spec §10 / §15 numerical-baseline witness contract. We need 10 MAs whose Tier (i)+(ii) outputs are locked bit-exact in version control, regressed at every release tag. Drift = release blocker (per `lessons.md` "SKIP-as-pass arbitrator bug" — only PASS counts as PASS).

Selection rule: from the just-built atlas.csv (Task 22 was a 5-review smoke; rebuild on full data here), pick

- **5 "expected-flip" candidates:** `decision_flip == True` AND `k >= 6` AND `baseline_risk_sd >= 0.15`
- **5 "expected-stable" candidates:** `decision_flip == False` AND `sign_flip == False` AND `k >= 6` AND pooled-IV CI does not cross null

Sort each candidate set by `k` descending (more studies = more stable signal); take top 5.

- [ ] **Step 1: Run full atlas build (no --limit)**

```bash
cd C:/Projects/cora && python -m cora build-atlas
```

Expected: `OK  wrote outputs/atlas.csv: ~4500-5000 rows` (rough; primary + sensitivity combined).

- [ ] **Step 2: Write the proposal script**

```python
# C:\Projects\cora\scripts\propose_baseline_10.py
"""Propose the 10 numerical-baseline witness MAs from outputs/atlas.csv.

Selection criteria documented in tests/fixtures/baseline_selection.md.
Output: prints proposal table; user reviews + locks manually before Task 24.
"""
import pandas as pd
from pathlib import Path

ATLAS = Path("outputs/atlas.csv")


def main():
    df = pd.read_csv(ATLAS)
    flippers = df[(df.decision_flip) & (df.k >= 6) & (df.baseline_risk_sd >= 0.15)]
    flippers = flippers.sort_values("k", ascending=False).head(5)
    stable = df[(~df.decision_flip) & (~df.sign_flip) & (df.k >= 6) &
                (~((df.pooled_iv_or_low < 1) & (df.pooled_iv_or_high > 1)))]
    stable = stable.sort_values("k", ascending=False).head(5)
    out = pd.concat([flippers.assign(witness_role="flip"),
                     stable.assign(witness_role="stable")])
    print(out[["review_id", "analysis_group", "analysis_number", "subgroup_number",
               "k", "baseline_risk_sd", "tier_i_implied_or", "tier_ii_marginal_or",
               "pooled_iv_or", "decision_flip", "sign_flip", "witness_role"]].to_string())


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run + review proposed selection**

```bash
python C:/Projects/cora/scripts/propose_baseline_10.py | tee /tmp/baseline_10_proposal.txt
```

User-action: visually inspect the 10 rows. If any look pathological (k=3 squeaks through, marginal_or astronomical, etc.) bump the criteria and re-run.

- [ ] **Step 4: Document the selection rule + locked picks**

```markdown
<!-- C:\Projects\cora\tests\fixtures\baseline_selection.md -->
# 10-MA Numerical Baseline Witness Contract

Spec §10 / §15. These 10 MAs lock the engine's Tier (i) + Tier (ii) +
flip outputs bit-exact at every CoRA release tag. Drift = release blocker.

## Selection rule
- 5 expected-flip MAs: decision_flip == True AND k >= 6 AND baseline_risk_sd >= 0.15
- 5 expected-stable MAs: decision_flip == False AND sign_flip == False AND k >= 6 AND pooled-IV CI does not cross null
- Sort by k DESC; take top 5 of each.

## Locked picks (run propose_baseline_10.py to populate)
| review_id | analysis_group | analysis_number | subgroup_number | k | role |
|-----------|----------------|-----------------|-----------------|---|------|
| TBD       | TBD            | TBD             | TBD             | TBD | flip |
| (8 more)  | …              | …               | …               | …   | …    |
```

User fills in the table from the proposal output.

- [ ] **Step 5: Commit**

```bash
git add scripts/propose_baseline_10.py tests/fixtures/baseline_selection.md
git commit -m "task23: propose-baseline-10 + selection rule for numerical witness"
```

---

### Task 24: Lock `baseline_10_mas.json` fixture

**Files:**
- Create: `C:\Projects\cora\scripts\lock_baseline_10.py`
- Create: `C:\Projects\cora\tests\fixtures\baseline_10_mas.json`

**Why:** From the 10 MAs picked in Task 23, dump full atlas-row dicts to `baseline_10_mas.json`. This file is the contract; tests in Task 25 compare bit-exact against it.

- [ ] **Step 1: Write the lock script**

```python
# C:\Projects\cora\scripts\lock_baseline_10.py
"""Lock the 10-MA fixture from outputs/atlas.csv into tests/fixtures/baseline_10_mas.json.

Reads the 10 (review_id, analysis_group, analysis_number, subgroup_number)
quadruples from tests/fixtures/locked_keys.txt (one per line, comma-sep);
writes a JSON list of full atlas rows.
"""
import json
import math
from pathlib import Path
import pandas as pd

ATLAS = Path("outputs/atlas.csv")
KEYS = Path("tests/fixtures/locked_keys.txt")
OUT = Path("tests/fixtures/baseline_10_mas.json")


def main():
    df = pd.read_csv(ATLAS)
    rows = []
    for line in KEYS.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rid, ag, an, sn = [x.strip() for x in line.split(",")]
        sn_val = float("nan") if sn.lower() in ("nan", "") else float(sn)
        m = df[(df.review_id == rid) &
               (df.analysis_group == int(ag)) &
               (df.analysis_number == int(an))]
        if math.isnan(sn_val):
            m = m[m.subgroup_number.isna()]
        else:
            m = m[m.subgroup_number == sn_val]
        assert len(m) == 1, f"expected 1 row for {line}, got {len(m)}"
        rec = m.iloc[0].to_dict()
        for k, v in list(rec.items()):
            if isinstance(v, float) and math.isnan(v):
                rec[k] = None
        rows.append(rec)
    OUT.write_text(json.dumps(rows, indent=2, sort_keys=True))
    print(f"OK  locked {len(rows)} rows → {OUT}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: User creates `tests/fixtures/locked_keys.txt`**

```
# format: review_id, analysis_group, analysis_number, subgroup_number
# from Task 23 proposal — 5 flip + 5 stable
# (USER FILLS THIS BEFORE RUNNING lock_baseline_10.py)
```

- [ ] **Step 3: Run the lock script**

```bash
python C:/Projects/cora/scripts/lock_baseline_10.py
```

Expected: `OK  locked 10 rows → tests/fixtures/baseline_10_mas.json`.

- [ ] **Step 4: Commit (fixture IS tracked — it's the contract)**

```bash
git add scripts/lock_baseline_10.py tests/fixtures/locked_keys.txt tests/fixtures/baseline_10_mas.json
git commit -m "task24: lock baseline_10_mas.json — numerical witness contract"
```

---

### Task 25: Bit-exact regression test against `baseline_10_mas.json`

**Files:**
- Create: `C:\Projects\cora\tests\test_baseline_witness.py`

**Why:** Spec §10 / §15. Tests load each of the 10 MAs from Pairwise70, re-run `analyze_ma`, and assert every numeric field matches the locked JSON to `abs_tol=1e-9` (deterministic with seeded bootstrap).

- [ ] **Step 1: Write the regression test**

```python
# C:\Projects\cora\tests\test_baseline_witness.py
import json
import math
from pathlib import Path
import pandas as pd
import pytest
from cora.io.pairwise70_loader import load_review
from cora.scope import iter_ma_slices, AnalysisKey, Scope
from cora.atlas import analyze_ma

FIX = Path(__file__).parent / "fixtures" / "baseline_10_mas.json"
NUMERIC_TOL = 1e-9


@pytest.fixture(scope="module")
def witnesses():
    return json.loads(FIX.read_text())


def test_baseline_witness_bit_exact(witnesses):
    s = Scope(min_baseline_risk_sd=0.1)
    for w in witnesses:
        df = load_review(w["review_id"])
        sn = w["subgroup_number"]
        # find the matching slice
        match = None
        for ma in iter_ma_slices(df, w["review_id"]):
            same_ag = ma.key.analysis_group == w["analysis_group"]
            same_an = ma.key.analysis_number == w["analysis_number"]
            same_sn = (math.isnan(ma.key.subgroup_number) and sn is None) or \
                      (sn is not None and ma.key.subgroup_number == sn)
            if same_ag and same_an and same_sn:
                match = ma
                break
        assert match is not None, f"witness {w['review_id']} not found"
        recomputed = analyze_ma(match, scope_class=w["scope_class"])
        for k, expected in w.items():
            actual = recomputed[k]
            if expected is None:
                assert actual is None or (isinstance(actual, float) and math.isnan(actual)), \
                    f"{w['review_id']} {k}: expected null, got {actual}"
            elif isinstance(expected, bool):
                assert actual == expected, f"{w['review_id']} {k}: {expected} vs {actual}"
            elif isinstance(expected, (int, float)):
                assert math.isclose(actual, expected, abs_tol=NUMERIC_TOL), \
                    f"{w['review_id']} {k}: {expected} vs {actual} (tol {NUMERIC_TOL})"
            else:
                assert actual == expected, f"{w['review_id']} {k}: {expected} vs {actual}"
```

- [ ] **Step 2: Run, expect pass**

```bash
pytest tests/test_baseline_witness.py -v
```

Expected: `1 passed`. If FAIL: do NOT relax the tolerance — it indicates real numerical drift; track via STUCK_FAILURES.md per `rules.md` "Bounded verify-fix-rerun".

- [ ] **Step 3: Commit**

```bash
git add tests/test_baseline_witness.py
git commit -m "task25: bit-exact regression test against baseline_10_mas.json (tol 1e-9)"
```

---

### Task 26: README + CHANGELOG + Sentinel scan clean

**Files:**
- Create: `C:\Projects\cora\README.md`
- Create: `C:\Projects\cora\CHANGELOG.md`

- [ ] **Step 1: Write README**

```markdown
# CoRA — Causal Reproduction Atlas

The fifth Pairwise70 atlas. Quantifies how often Cochrane binary-outcome
meta-analyses report a pooled inverse-variance effect estimate that
disagrees in direction, decision, or magnitude with the average causal
effect, using a three-tier causal-estimand hierarchy.

**Status:** Plan 1 (engine) shipping at v0.1.0-engine. Plans 2 (validation γ→β→α)
and 3 (dashboard + paper + E156) follow.

**Spec:** [`docs/superpowers/specs/2026-04-29-cora-design.md`](docs/superpowers/specs/2026-04-29-cora-design.md)

## Quick start

```
pip install -e .[dev]
python scripts/preflight.py            # verify Pairwise70 + R + py deps
python -m cora scope-baseline          # writes outputs/scope_baseline.json
python -m cora build-atlas             # writes outputs/atlas.csv
pytest -q                              # full test suite (>=40 tests)
```

## Sibling atlases
- [repro-floor-atlas](https://github.com/mahmood726-cyber/repro-floor-atlas) — numerical reproducibility
- [pi-atlas](https://github.com/mahmood726-cyber/pi-atlas) — PI calibration
- [responder-floor-atlas](https://github.com/mahmood726-cyber/responder-floor-atlas) — empirical MID ratios
- [cochrane-modern-re](https://github.com/mahmood726-cyber/cochrane-modern-re) — DL→REML+HKSJ flip rate

## Cited as technique-prior
- [nur-cardiorenal-poc (NUR-PCE)](https://github.com/mahmood726-cyber/nur-cardiorenal-poc) — single-drug patient-conditional posterior

## Layout
```
src/cora/                # package
  scope.py               # binary + SD>0.1 filter
  tier_i.py              # pooled risk-difference (lower bound)
  tier_ii.py             # g-formula on empirical baseline-risk dist (PRIMARY)
  tier_iii.py            # transportable target ATE (skeleton in Plan 1)
  flips.py               # 4-rung causally-misleading hierarchy
  atlas.py               # per-MA orchestrator + ATLAS_COLUMNS schema
  atlas_writer.py        # deterministic CSV writer
  io/                    # Pairwise70 loader + path resolver
tests/                   # pytest suite
  fixtures/              # 10-MA numerical witness contract (locked)
scripts/                 # preflight + R cross-validation + lock helpers
outputs/                 # atlas.csv + scope_baseline.json (gitignored)
docs/superpowers/        # spec + plans
```

## Test contract
- 10-MA bit-exact numerical baseline (`tests/fixtures/baseline_10_mas.json`)
- R cross-validation of Tier (i) RD pooling against `meta::metabin` at tol 1e-6
- Sentinel pre-push hook installed; 0 BLOCK at every release tag

## Citation
Crossref DOI minted at v1.0.0 release (Plan 3).
```

- [ ] **Step 2: Write CHANGELOG**

```markdown
# Changelog

All notable changes to CoRA. Format: Keep a Changelog. Versioning: SemVer-ish
with atlas conventions (`v0.x.y` = development, `v1.0.0` = first release).

## [Unreleased]

## [0.1.0-engine] - 2026-MM-DD
### Added
- Plan 1 engine: scope filter (binary + control-arm SD>0.1), Tier (i) RD pooling,
  Tier (ii) g-formula on empirical baseline-risk (PRIMARY), Tier (iii) skeleton,
  4-rung flips hierarchy, `atlas.csv` writer.
- 10-MA bit-exact numerical witness contract.
- R cross-validation against `meta::metabin` at tol 1e-6.
- Sentinel pre-push hook.
- CLI: `python -m cora scope-baseline`, `python -m cora build-atlas`.

### Deferred to Plan 2
- Tier (iii) IHME mapping enrichment.
- γ simulation validation panel.
- β IPD-subset validation panel.
- α AACT forward-validation panel (HEADLINE).
```

- [ ] **Step 3: Run Sentinel scan**

```bash
cd C:/Projects/cora && python -m sentinel scan --repo .
```

Expected: `0 BLOCK`. Any WARN documented in CHANGELOG under "Sentinel WARN baseline".

- [ ] **Step 4: Commit**

```bash
git add README.md CHANGELOG.md
git commit -m "task26: README + CHANGELOG; Sentinel 0 BLOCK confirmed"
```

---

### Task 27: Tag v0.1.0-engine

**Files:** none (git tag only).

- [ ] **Step 1: Final full-suite run**

```bash
cd C:/Projects/cora && pytest -q
```

Expected: all tests pass (target ≥ 30 tests across all modules; numerical-witness `1 passed`; R cross-val either passes with R available or skips clean).

- [ ] **Step 2: Final Sentinel scan**

```bash
python -m sentinel scan --repo .
```

Expected: `0 BLOCK`.

- [ ] **Step 3: Replace `[0.1.0-engine] - 2026-MM-DD` placeholder in CHANGELOG with today's date**

```bash
cd C:/Projects/cora && python -c "
from pathlib import Path
import datetime
p = Path('CHANGELOG.md')
p.write_text(p.read_text().replace('[0.1.0-engine] - 2026-MM-DD',
                                   '[0.1.0-engine] - ' + datetime.date.today().isoformat()))
"
git add CHANGELOG.md && git commit -m "task27: stamp v0.1.0-engine release date in CHANGELOG"
```

- [ ] **Step 4: Tag the release**

```bash
git tag -a v0.1.0-engine -m "Plan 1 engine — scope + 3 tiers + 4 flips + atlas.csv + 10-MA witness"
git tag --list
```

Expected output includes `v0.1.0-engine`.

- [ ] **Step 5: Verify the tagged tree builds clean from scratch**

```bash
cd /tmp && rm -rf cora-verify && git clone C:/Projects/cora cora-verify
cd cora-verify && pip install -e .[dev] -q && pytest -q
```

Expected: tests pass on a fresh clone.

- [ ] **Step 6: Stop. Plan 1 done.**

Plan 2 (validation γ→β→α) is the next plan — write it as `docs/superpowers/plans/YYYY-MM-DD-cora-validation.md` after Plan 1 is reviewed and confirmed shipped. Do NOT start Plan 2 until v0.1.0-engine is tagged and reviewed.

---

## Self-review — spec coverage

| Spec section | Plan tasks |
|---|---|
| §1 one-line summary | (definition; not a task) |
| §2 motivation | (definition; not a task) |
| §3 position in atlas family | T26 README, T27 tag |
| §4 scope (primary + sensitivity) | T6 (binary), T7 (SD), T8 (Scope class) |
| §5 Tier (i) RD | T9 (DL pool), T10 (back-transform), T11 (R xv) |
| §5 Tier (ii) g-formula PRIMARY | T12 (empirical dist), T13 (log-OR pool), T14 (marginal OR), T15 (bootstrap CI) |
| §5 Tier (iii) transportable | T16 (skeleton — full mapping is Plan 2) |
| §5 Tier (iv) NUR-PCE exemplar | (Plan 3 paper §6 — not a Plan-1 task) |
| §6 four-rung flips | T17 (a), T18 (b PRIMARY), T19 (c+d), T20 (aggregator) |
| §7 γ→β→α validation | (entire scope is Plan 2) |
| §8 architecture | T21 atlas.analyze_ma orchestrator |
| §9 repo layout | T1 scaffold + every module |
| §10 test contract | T11 R xv, T23-25 numerical witness, T2 Sentinel |
| §11 deliverables (engine subset) | T26 README, T27 tag |
| §12 submission cascade | (Plan 3 — paper draft) |
| §13 risks (engine-relevant) | T0 preflight (prereq risk), T16 (Tier-iii deferral), T11 (R-xv guards numerical drift) |
| §14 preregistration | T8 scope_baseline.json (item #1 lock; items #2–4 are Plan 2 prereqs) |
| §15 cross-rule compliance | T2 Sentinel hook + T9/T13 advanced-stats rules |
| §16 out of scope | (declared; not a task) |

No spec section has zero coverage from Plan 1 + later plans. Plan 1 covers everything except the validation panels (Plans 2) and deliverable-paper artefacts (Plan 3). 27 tasks total.
