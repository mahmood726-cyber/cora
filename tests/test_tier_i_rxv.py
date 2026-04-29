import math
import os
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
    assert math.isclose(py.rd, r["rd"], abs_tol=1e-6), (
        f"rd mismatch: py={py.rd:.10f} R={r['rd']:.10f} diff={abs(py.rd - r['rd']):.2e}"
    )
    assert math.isclose(py.se, r["rd_se"], abs_tol=1e-6), (
        f"se mismatch: py={py.se:.10f} R={r['rd_se']:.10f} diff={abs(py.se - r['rd_se']):.2e}"
    )
    assert math.isclose(py.tau2, r["tau2"], abs_tol=1e-6), (
        f"tau2 mismatch: py={py.tau2:.10f} R={r['tau2']:.10f} diff={abs(py.tau2 - r['tau2']):.2e}"
    )
