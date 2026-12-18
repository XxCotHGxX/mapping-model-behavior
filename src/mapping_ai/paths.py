"""Canonical workspace paths for cached catalogs, checkpoints, and empirical results."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
GOODFIRE_CACHE_DIR = DATA_DIR / "goodfire"
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
GPT2_RESULTS_DIR = RESULTS_DIR / "gpt2_aspd"
LLAMA_RESULTS_DIR = RESULTS_DIR / "llama_goodfire"
LLAMA_REAL_EDITS_DIR = RESULTS_DIR / "llama_real_edits"
FORECASTS_DIR = RESULTS_DIR / "forecasts"
FIGURES_DIR = RESULTS_DIR / "figures"
ATLAS_DIR = RESULTS_DIR / "atlas"


def ensure_dirs() -> None:
    """Create all canonical data and results directories."""
    for d in (
        DATA_DIR,
        GOODFIRE_CACHE_DIR,
        CHECKPOINTS_DIR,
        RESULTS_DIR,
        GPT2_RESULTS_DIR,
        LLAMA_RESULTS_DIR,
        LLAMA_REAL_EDITS_DIR,
        FORECASTS_DIR,
        FIGURES_DIR,
        ATLAS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
