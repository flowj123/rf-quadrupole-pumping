"""Filesystem-path helpers so the simulation scripts run from any directory.

Every simulation script starts with a small bootstrap block that adds the
repository root to ``sys.path``; it can then ``from common.paths import ...``
and reference data/output locations as absolute paths instead of relying on the
current working directory.
"""

from pathlib import Path

# Repository root (this file lives in <root>/common/paths.py).
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_ROOT = PROJECT_ROOT / "results"
FIGURES_ROOT = PROJECT_ROOT / "figures"

# Shared data assets used by several scripts.
COLORMAP_FILE = str(PROJECT_ROOT / "common" / "plotting" / "colormap.txt")
MEASUREMENT_DATA = str(PROJECT_ROOT / "results" / "samples" / "bunch_analysis_data.npz")


def results_dir(case_name=""):
    """Return the absolute path to ``results/<case_name>``, creating it if needed."""
    path = RESULTS_ROOT / case_name if case_name else RESULTS_ROOT
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def figures_dir(name=""):
    """Return the absolute path to ``figures/<name>``, creating it if needed."""
    path = FIGURES_ROOT / name if name else FIGURES_ROOT
    path.mkdir(parents=True, exist_ok=True)
    return str(path)
