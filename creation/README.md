# PA3 — S&P 500 dataset by risk behaviour

Builds the dataset described in `PA3_especificacion_dataset.md` (construction only: no scaling, no winsorizing, no clustering).

## Running

```bash
pip install -r requirements.txt
python build_dataset.py
```

Internet access is required the first time (Wikipedia + Yahoo Finance). Downloads are cached in `data/raw/`; later runs reuse the cache and produce exactly the same `features.csv` (its SHA-256 is stored in `metadata.json`). To refresh the data, delete the files in `data/raw/`.

The parameters (dates, benchmark, minimum coverage, batch size…) are constants at the top of `build_dataset.py`.

## Generated files

| File | Contents |
|---|---|
| `data/raw/prices.parquet`, `volume.parquet` | Adjusted prices and volume (dates × tickers, SPY included) |
| `data/raw/info.json` | Raw `yfinance .info` responses |
| `data/raw/constituents_wikipedia.csv` | Full Wikipedia table (cache) |
| `data/raw/units_check.json` | Evidence from the units check |
| `data/constituents.csv` | `ticker, name, gics_sector, gics_sub_industry` (included tickers only) |
| `data/features.csv` | `ticker` + 22 numeric features. **No sector or name** |
| `data/features_2020_2022.csv` | The 16 price/volume features over the 2020–2022 window |
| `data/fundamentals_raw.csv` | The 11 raw fundamental fields read from `.info` (for your own cleaning) |
| `data/returns.parquet` | Daily returns over the main window (for the Mantegna distance) |
| `data/metadata.json` | Parameters, dates, excluded tickers and reasons, versions, limitations |
| `data/data_quality_report.md` | Automatic quality report |

## Code

- `build_dataset.py` — orchestrator (download, filters, outputs, report).
- `features.py` — one function per feature (blocks A–E).
