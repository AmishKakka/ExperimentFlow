"""Column statistics used before the planner chooses a task or a target."""

from __future__ import annotations

import polars as pl


def _as_number(value):
    """Keep categorical text, and turn numeric describe() cells into numbers.

    Polars stores describe() stats for string columns as text, including
    null_count. Those counts have to be numbers before a hint is chosen.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if value != value:  # NaN
            return None
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
            return int(text)
        try:
            number = float(text)
        except ValueError:
            return value
        if "." in text or "e" in text.lower():
            return number
    return value


def dataframe_profile(df: pl.DataFrame) -> dict:
    """Build a per-column overview from ``DataFrame.describe()``.

    The planner sees this text when it decides what the dataset can support.
    """
    described = df.describe()
    by_stat = {}
    for row in described.to_dicts():
        by_stat[str(row.get("statistic"))] = row

    def stat(name: str, column: str):
        row = by_stat.get(name) or {}
        return _as_number(row.get(column))

    columns = []
    for name, dtype in df.schema.items():
        n_unique = int(df[name].n_unique())
        null_count = stat("null_count", name)
        null_count = int(null_count) if isinstance(null_count, float) else null_count
        hint = _column_hint(df.height, n_unique, null_count)
        columns.append(
            {
                "name": name,
                "dtype": str(dtype),
                "n_unique": n_unique,
                "null_count": null_count,
                "mean": stat("mean", name),
                "std": stat("std", name),
                "min": stat("min", name),
                "median": stat("50%", name),
                "max": stat("max", name),
                "hint": hint,
            }
        )

    lines = [f"rows={df.height} columns={df.width}"]
    for column in columns:
        lines.append(
            "{name} dtype={dtype} n_unique={n_unique} nulls={null_count} "
            "min={min} median={median} mean={mean} std={std} max={max} hint={hint}".format(
                **column
            )
        )
    return {
        "n_rows": df.height,
        "n_columns": df.width,
        "columns": columns,
        "prompt_text": "\n".join(lines),
    }


def _column_hint(n_rows: int, n_unique: int, null_count) -> str:
    if n_rows and null_count is not None and null_count / n_rows >= 0.4:
        return "mostly_missing"
    if n_rows and n_unique >= n_rows:
        return "identifier"
    if n_unique <= 12:
        return "low_cardinality"
    return "feature"
