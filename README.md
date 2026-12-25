# Missing Values Imputation

Inspect missing cells and numeric sample standard deviations, then fill gaps with mean, median, mode, forward fill, or backward fill. Numeric columns use the selected numeric strategy; categorical columns use their most common value. Input errors and columns with no usable values produce clear messages.

## Setup

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

## Run

```sh
python imputation.py dirty_data.csv --strategy ffill --output cleaned_data.csv
python imputation.py dirty_data.csv --strategy median
```

Strategies are `mean`, `median`, `mode`, `ffill`, and `bfill`. The default is `ffill`. A JSON summary reports the input's row and column counts, missing values, and standard deviations before the cleaned CSV is written.

## Test

```sh
python -m unittest discover -v
```
