# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Small shared helpers."""

import pandas as pd


def to_markdown(table: pd.DataFrame, index: bool = False) -> str:
    """Render a DataFrame as a GitHub markdown table (no extra dependency)."""
    if index:
        table = table.reset_index()
    cols = [str(c) for c in table.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in table.itertuples(index=False):
        cells = [str(v).replace("|", "/") for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
