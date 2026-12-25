"""Summarize and impute missing values in a CSV dataset."""

import argparse
import json
from pathlib import Path

import pandas as pd

STRATEGIES = ("mean", "median", "mode", "ffill", "bfill")


def _validate_frame(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")
    if frame.empty or len(frame.columns) == 0:
        raise ValueError("Input data must contain at least one row and one column.")


def summarize_dataset(frame: pd.DataFrame) -> dict[str, object]:
    """Report missing-cell counts and sample standard deviations."""
    _validate_frame(frame)
    numeric = frame.select_dtypes(include="number")
    deviations = numeric.std()
    return {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "missing_values": {str(column): int(frame[column].isna().sum()) for column in frame.columns},
        "standard_deviation": {
            str(column): float(value) if pd.notna(value) else None
            for column, value in deviations.items()
        },
    }


def impute_missing_values(frame: pd.DataFrame, strategy: str = "ffill") -> pd.DataFrame:
    """Return a filled copy; categorical columns use their most common value."""
    _validate_frame(frame)
    if not isinstance(strategy, str) or strategy not in STRATEGIES:
        raise ValueError(f"Strategy must be one of: {', '.join(STRATEGIES)}.")
    result = frame.copy()
    if strategy == "ffill":
        result = result.ffill().bfill()
    elif strategy == "bfill":
        result = result.bfill().ffill()
    else:
        for column in result.columns:
            values = result[column]
            if not values.isna().any():
                continue
            observed = values.dropna()
            if observed.empty:
                raise ValueError(f"Column '{column}' contains no non-missing values to use for imputation.")
            if strategy in {"mean", "median"} and pd.api.types.is_numeric_dtype(values):
                replacement = values.mean() if strategy == "mean" else values.median()
            else:
                modes = observed.mode(dropna=True)
                if modes.empty:
                    raise ValueError(f"Column '{column}' has no usable value for imputation.")
                replacement = modes.iloc[0]
            result[column] = values.fillna(replacement)
    if result.isna().any().any():
        missing = [str(column) for column in result.columns if result[column].isna().any()]
        raise ValueError("Could not fill every missing value in: " + ", ".join(missing))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect missing data and apply a documented imputation strategy.")
    parser.add_argument("input_csv", type=Path, help="CSV file to inspect")
    parser.add_argument("--strategy", choices=STRATEGIES, default="ffill", help="mean, median, mode, forward fill, or backward fill")
    parser.add_argument("--output", type=Path, default=Path("cleaned_data.csv"), help="Destination CSV (default: cleaned_data.csv)")
    args = parser.parse_args()
    try:
        if not args.input_csv.is_file():
            raise ValueError(f"Input file does not exist: {args.input_csv}")
        frame = pd.read_csv(args.input_csv)
        before = summarize_dataset(frame)
        cleaned = impute_missing_values(frame, args.strategy)
        cleaned.to_csv(args.output, index=False)
    except (OSError, pd.errors.ParserError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps({"strategy": args.strategy, "before": before, "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
