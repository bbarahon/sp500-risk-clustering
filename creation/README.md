# creation — building the S&P 500 risk dataset

This folder downloads the data and builds the 22 risk features for every S&P 500 stock, as
described in `PA3_especificacion_dataset.md`. It only *builds* the dataset: no cleaning, no
scaling, no winsorizing and no clustering. Those come later, in `preprocessing/`.

## Running it

```bash
pip install -r requirements.txt
python creation/build_dataset.py
```

The first run needs internet access (Wikipedia for the list of companies, Yahoo Finance for
prices and fundamentals). Every download is cached in `data/raw/`, so later runs reuse it and
produce exactly the same `features.csv` (its SHA-256 fingerprint is stored in `metadata.json`, so
you can check). To refresh the data, delete the cache files in `data/raw/`.

All the settings (dates, benchmark, minimum coverage, batch size…) are constants at the top of
`build_dataset.py`.

## What it produces

**`data/raw datasets/`** — the feature tables, the input of `preprocessing/`

| File | Contents |
|---|---|
| `features.csv` | `ticker` + the 22 numeric features. **No sector and no name**, on purpose |
| `features_2020_2022.csv` | The 16 price/volume features over the 2020–2022 window (for robustness checks) |
| `fundamentals_raw.csv` | The 11 raw fundamental fields read from `.info`, untouched |

**`data/raw/`** — supporting data and the download cache

| File | Contents |
|---|---|
| `constituents.csv` | `ticker, name, gics_sector, gics_sub_industry` for the included stocks. Only for the final validation |
| `returns.parquet` | Daily returns over the main window (for correlation-based distances) |
| `metadata.json` | Parameters, dates, excluded tickers and why, library versions, known limitations |
| `prices.parquet`, `volume.parquet`, `info.json`, `constituents_wikipedia.csv`, `units_check.json` | Download cache; recreated automatically when missing |

**`data/data_quality_report.md`** — the automatic quality report (coverage, missing values,
correlations, SPY sanity check, units check, acceptance criteria).

## Code

- `build_dataset.py` — the orchestrator: download, filters, outputs and report.
- `features.py` — one function per feature, grouped in blocks A–E.
