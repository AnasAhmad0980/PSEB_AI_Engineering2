# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Loading helpers: read the raw daily files into one DataFrame."""

from pathlib import Path

import pandas as pd

from src import config


def load_raw(raw_dir: Path = config.RAW_DIR, pattern: str = config.RAW_GLOB) -> pd.DataFrame:
    """Read every raw daily 311 file in ``raw_dir`` and stack them.

    All columns are read as text (``dtype=str``) so that nothing is silently
    converted; type fixing is the job of the cleaning step, where every
    conversion is counted.

    Raises:
        FileNotFoundError: if no file matches ``pattern`` (with a hint on how
            to download the data).
    """
    files = sorted(Path(raw_dir).glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No raw files matching '{pattern}' in {raw_dir}. "
            "Run `python -m src.download_data` first."
        )
    frames = []
    for path in files:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
        frame["source_file"] = path.name  # keep lineage: which file a row came from
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def load_population(path: Path = config.POPULATION_FILE) -> pd.DataFrame:
    """Read the borough population lookup table used for the SQL join."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Lookup table not found: {path}")
    return pd.read_csv(path)
