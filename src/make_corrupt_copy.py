# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Make a deliberately corrupted COPY of the raw data (quality-gate demo).

The real raw files are only read. The corrupted copy goes to
data/tmp/corrupted/ (git-ignored). About ``--fraction`` of the rows get one of
these faults: unparseable created_date, a made-up borough, coordinates of 0,
or a closed_date before the created_date.

Usage:
    python -m src.make_corrupt_copy                 # 20% of rows corrupted
    python -m src.make_corrupt_copy --fraction 0.05 # mild corruption (gate passes)
"""

import argparse
import gzip
from pathlib import Path

import numpy as np

from src import config
from src.load import load_raw

OUT_DIR = config.ROOT / "data" / "tmp" / "corrupted"


def corrupt(df, fraction: float, seed: int = config.RANDOM_STATE):
    """Return a copy of ``df`` where ``fraction`` of rows have one injected fault."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    n_bad = int(len(out) * fraction)
    rows = rng.choice(out.index.to_numpy(), size=n_bad, replace=False)
    groups = np.array_split(rows, 4)  # four fault types, equal share each
    out.loc[groups[0], "created_date"] = "not-a-date"
    out.loc[groups[1], "borough"] = "ATLANTIS"
    out.loc[groups[2], ["latitude", "longitude"]] = "0"
    out.loc[groups[3], "closed_date"] = "2001-01-01T00:00:00.000"
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fraction", type=float, default=0.20)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    if not 0 <= args.fraction <= 1:
        parser.error("--fraction must be between 0 and 1")

    raw = load_raw()
    bad = corrupt(raw, args.fraction)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in bad.groupby("source_file"):
        with gzip.open(args.out_dir / name, "wt", encoding="utf-8") as fh:
            part.drop(columns="source_file").to_csv(fh, index=False)
    print(f"Wrote corrupted copy ({args.fraction:.0%} of {len(bad):,} rows) to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
