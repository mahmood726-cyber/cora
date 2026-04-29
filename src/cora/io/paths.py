"""Candidate-root path discovery for external data on Windows.

Per lessons.md: never hardcode one drive. Env vars override; defaults
fall through to common Windows locations; fail closed if nothing resolves.

sentinel:skip-file candidate fallbacks for OS-level data discovery, guarded by env-var priority — config, not deployment
"""
import os
from pathlib import Path

_DEFAULT_PAIRWISE70_CANDIDATES = (
    r"C:\Projects\Pairwise70\data",
    r"D:\Projects\Pairwise70\data",
)


def resolve_pairwise70_root(candidates=_DEFAULT_PAIRWISE70_CANDIDATES) -> Path:
    """Resolve Pairwise70 root from env var or candidate directories.

    Args:
        candidates: Tuple of candidate paths to try if env var not set.

    Returns:
        Path to Pairwise70 root directory.

    Raises:
        FileNotFoundError: If no path resolves and exists.
    """
    env = os.environ.get("CORA_PAIRWISE70_ROOT")
    chain = (env,) + tuple(candidates) if env else tuple(candidates)
    for c in chain:
        if c and Path(c).exists():
            return Path(c)
    raise FileNotFoundError(
        "Pairwise70 root not found. Set CORA_PAIRWISE70_ROOT or place data at "
        + " or ".join(candidates)
    )
