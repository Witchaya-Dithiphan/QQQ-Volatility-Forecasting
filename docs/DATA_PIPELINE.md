# Data pipeline

How the raw price file becomes the datasets the models train on, what each step guarantees, and what is still missing. For the project overview, see the [README](../README.md).

## Overview

The pipeline is a batch job in pandas with two entry points. Each writes CSV data and JSON reports.

| Command | Does | Code |
|---|---|---|
| `python -m src.run_data_pipeline` | Raw snapshot to labelled splits | [`run_data_pipeline.py`](../src/run_data_pipeline.py) |
| `python -m src.run_spike_analysis` | Labelled splits to the two training sets | [`run_spike_analysis.py`](../src/run_spike_analysis.py) |

```mermaid
flowchart TD
    subgraph P1["run_data_pipeline"]
        S[("qqq_daily.csv<br/>2,512 rows")] --> C["clean_data.py<br/>2,512 rows"]
        C --> F["build_features.py<br/>2,512 rows, 8 features"]
        F --> T["build_targets.py<br/>volatility of the next 5 days"]
        T --> D["split_data.py<br/>drop 25 incomplete rows: 2,487"]
        D --> TR["Train<br/>1,733"]
        D --> VA["Validation<br/>371"]
        D --> TE["Test<br/>373"]
        TR --> Q["build_targets.py<br/>threshold from Train (0.2531),<br/>applied to all three"]
        VA --> Q
        TE --> Q
        Q --> L[("Labelled splits")]
    end
    subgraph P2["run_spike_analysis"]
        L --> SP["detect_spikes.py<br/>limit from Train: 4.65%"]
        SP --> W[("With spikes<br/>1,733 rows")]
        SP --> N[("Without spikes<br/>1,520 rows")]
    end
```

## Row counts

Every row that disappears has a reason.

| Step | Rows |
|---|---:|
| Raw snapshot, 2016-08-31 to 2026-08-28 | 2,512 |
| After cleaning (no bad rows found) | 2,512 |
| Without the first 20 days (features need history) and last 5 (no future yet) | 2,487 |
| Without the two 5-day gaps | 2,477 |

| Set | Rows | Dates | High-volatility days |
|---|---:|---|---:|
| Train | 1,733 | 2016-09-29 to 2023-08-18 | 25.0% |
| Validation | 371 | 2023-08-28 to 2025-02-19 | 9.2% |
| Test | 373 | 2025-02-27 to 2026-08-21 | 19.6% |

## Steps

### 1. Verify the snapshot

The row count, date range and SHA-256 of the raw file must match [`qqq_daily_snapshot.json`](../data/manifests/qqq_daily_snapshot.json). If they do not, the run stops before writing anything.

Nasdaq serves a rolling 10-year window, so the same file cannot be downloaded later. That is why the CSV is committed. New downloads go to a separate file and never replace the snapshot.

### 2. Clean

Converts types, sorts from oldest to newest and removes rows that break a rule: missing values, prices at or below zero, a high below the low, an open outside the day's range, or negative volume. Identical duplicate dates are merged. Two different records for the same date stop the run, because the code cannot know which is right.

The current snapshot has no bad rows. The report still lists a count for each rule.

### 3. Build features

| Column | Meaning |
|---|---|
| `return_1d` | Price change since the previous day |
| `return_5d` | Price change over 5 days |
| `historical_volatility_5d` | Volatility of the last 5 daily returns, annualised |
| `historical_volatility_20d` | The same over 20 days |
| `intraday_range` | (High - Low) / Close |
| `sma_ratio_5_20` | 5-day average price / 20-day average price |
| `rsi_14` | Relative strength index, Wilder's method, 14 days |
| `volume_zscore_20` | How unusual the volume is against the last 20 days |

Every feature uses only day t and earlier, and is known after the market closes on day t.

### 4. Build the targets

| Column | Meaning |
|---|---|
| `target_volatility_5d` | Sample standard deviation of the returns on days t+1 to t+5, multiplied by √252 |
| `target_high_volatility` | 1 if that value is above the 75th percentile of Train, otherwise 0 |

The label is added after the split, because its threshold must come from Train alone.

### 5. Split by time

70% / 15% / 15% in date order, with 5 rows removed at each boundary. The gap equals the target's horizon: the last Train row looks ahead to 2023-08-25, and Validation starts on 2023-08-28.

### 6. Separate the spikes

A spike is a day whose absolute return is above Q3 + 3 × IQR of Train, which is 4.65%. There are 19 in Train, none in Validation and 4 in Test.

One spike affects more than its own row: the targets of the 5 days before it and the rolling features of the 19 days after it. The "without spikes" set removes that whole window, 213 rows in total. Validation and Test are never filtered, only flagged.

## Safety

| Risk | What the code does |
|---|---|
| The raw file changes | Its hash is checked at the start and compared again at the end |
| An output path points to the raw data, even through a link | A check before the first write rejects it |
| A rerun overwrites results by accident | It refuses unless `--overwrite-generated` is given, and then replaces only the files it declares |
| A step fails halfway | The error names the step and warns that some outputs may remain |
| Someone edits a dataset by hand | The model loader compares its SHA-256 with the approved value and refuses it |
| The test set is read too early | The loader denies access by default. The final evaluation needs an explicit flag and writes a [receipt](../outputs/modeling/finalize_receipt.json) |

To try a run without touching the main outputs, use `--output-root <folder>`.

## Tests

| What is checked | Where |
|---|---|
| Features built on a shortened history equal the full build | [`test_audit_guards.py`](../tests/test_audit_guards.py) |
| Changing future prices does not change past features | [`test_leakage.py`](../tests/test_leakage.py) |
| Stored features match a separate NumPy calculation | [`test_audit_guards.py`](../tests/test_audit_guards.py) |
| No date appears in two sets, and the gap covers the horizon | [`test_audit_guards.py`](../tests/test_audit_guards.py) |
| Raw data and manifest cannot be overwritten | [`test_snapshot_write_guards.py`](../tests/test_snapshot_write_guards.py) |

On 24 December 2026 the pipeline was run twice from a fresh checkout. The data files from both runs were byte-identical.

## Known limitations

- **No transaction across steps.** If step 4 fails, the files from steps 2 and 3 stay on disk. The fix is to rerun.
- **Hashes work on Windows only.** pandas writes the operating system's line endings, so the same data gets a different hash on Linux. Fixing the line ending would mean regenerating every stored hash.
- **Full rebuild every time.** This takes seconds for 2,512 rows. A larger or growing dataset would need incremental loads.
- **No scheduler or alerts.** The input is a fixed snapshot, so there is nothing to schedule.
- **Prices from 2026 were not compared with a second source.** Only internal consistency was checked.

The full audit, with evidence for each finding, is in [`DATA_PIPELINE_AUDIT.md`](audit/DATA_PIPELINE_AUDIT.md) (Thai).
