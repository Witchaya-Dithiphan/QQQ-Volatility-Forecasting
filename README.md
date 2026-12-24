# QQQ Volatility Forecasting

![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data_pipeline-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-19_models-013243?logo=numpy&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-1%2C300%2B_tests-0A9EDC?logo=pytest&logoColor=white)

[ภาษาไทย](README.th.md)

**How much will the market move over the next five days?** This project turns 10 years of daily prices for QQQ, a fund that tracks the Nasdaq-100, into a checked dataset, then tests whether 19 machine learning models can answer that question better than a simple rule.

It predicts the size of price moves (volatility), not whether the price goes up or down.

| 2,512 | 8 | 19 | 1 |
|:---:|:---:|:---:|:---:|
| trading days, 2016 to 2026 | features per day | models implemented in NumPy | reading of the test set for the main results |

**The short answer:** the best model scored 0.60 against 0.54 for the rule "the next five days will be like the last five". With this much data, that gap is too small to call a clear win.

[The data](#the-data) · [Pipeline](#the-data-pipeline) · [No data leakage](#how-data-leakage-is-prevented) · [Results](#results) · [Run it](#run-it) · [Limitations](#limitations) · [Team](#team)

## The data

![Volatility of the next five days from 2016 to 2026, split by time into train, validation and test, with peaks of 150% in March 2020 and 116% in April 2025](docs/images/volatility-timeline.png)

Most weeks are calm and a few are extreme. The project asks two questions about each day:

- **Regression:** what will the volatility of the next five days be?
- **Classification:** will it be high, meaning above 25.3%? That line is the top quarter of the training period.

It also asks one research question: **does removing extreme days (spikes) from the training data help?** Every model is trained twice, with and without them.

## The data pipeline

```mermaid
flowchart TD
    RAW[("Raw snapshot<br/>2,512 days")] --> CLEAN["Check and clean<br/>stop if the SHA-256 changed"]
    CLEAN --> FEAT["Build 8 features from past days<br/>and the target from the next 5"]
    FEAT --> SPLIT["Split by time and label<br/>70 / 15 / 15, 5-day gaps"]
    SPLIT --> A[("Train with spikes<br/>1,733 rows")]
    SPLIT -->|remove spikes| B[("Train without spikes<br/>1,520 rows")]
    SPLIT --> E[("Validation 371 rows<br/>Test 373 rows")]
    A --> ML["19 models"]
    B --> ML
    E --> ML
```

Two commands build everything from the raw file to the model inputs, in about 10 seconds on a desktop PC.

| Decision | Why |
|---|---|
| The raw file is committed with a SHA-256 fingerprint | Nasdaq only serves a rolling 10-year window, so the same file cannot be downloaded again |
| The fingerprint is checked before the first step and after the last | A changed input stops the run instead of quietly changing the results |
| All output paths are checked before anything is written | A wrong path cannot overwrite the raw data |
| Existing outputs are replaced only with `--overwrite-generated` | A rerun is always deliberate |
| Models check the fingerprint of the datasets they load | A model cannot train on data that differs from the approved version |

Running the pipeline twice gives byte-identical files. The details, including every column, are in [**Data pipeline**](docs/DATA_PIPELINE.md).

## How data leakage is prevented

Leakage means the model sees information it would not have on the day of the forecast. It makes results look good and then fail in real use.

![Top: each row uses features from day t and earlier, and a target from the next five days. Bottom: five unused days separate Train from Validation](docs/images/row-and-gap.png)

- The split follows time and is never shuffled.
- Five days are dropped between sets, because each target looks five days ahead.
- Thresholds and scaling are learned from Train only.
- The models and settings were locked before the test set was opened, and the code refuses a second reading unless a written reason is given.
- Tests check these rules. One rebuilds the features on shortened histories and confirms that later prices never change earlier values.

## Results

![Average precision of 13 classifiers and two baselines on the test set. The MLP scores 0.60 and the persistence baseline 0.54, with wide overlapping intervals](docs/images/test-scores.png)

<sub>Trained with spikes. Average precision measures how well high-volatility days are ranked above normal ones. Always guessing the same class scores 0.20.</sub>

1. **Volatility is partly predictable, but a simple rule captures most of it.** Most models land close to the "same as the last five days" rule.
2. **For the exact value, Elastic Net had 15% lower error (RMSE) than always predicting the average**: 0.117 against 0.138. The intervals overlap here too.
3. **Removing spikes showed no clear benefit.** Differences were mostly smaller than the uncertainty and pointed in both directions.
4. **The best classifier fails when it matters most.** In the 54 test days around a spike, its ROC-AUC is 0.53, close to a coin flip. On the other 319 days it is 0.77.

<details><summary>Exact numbers for the models chosen before the test</summary>

`with_spike` and `non_spike` are the training sets with and without spikes. `test_low` and `test_high` are the 95% interval. Higher is better for `average_precision`, lower for `rmse`.

<!-- BEGIN GENERATED: outputs/modeling/report/tables/test_headline_summary.md -->
### Locked headline models: Validation score, one-shot Test score and the best baseline

| task | variant | headline | metric | validation | test | test_low | test_high | rank_on_test | best_baseline | baseline_test | beats_baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| classification | with_spike | mlp | average_precision | 0.2668 | 0.5991 | 0.2605 | 0.7603 | 1 of 13 | baseline_persistence | 0.5365 | yes |
| classification | non_spike | random_forest | average_precision | 0.3010 | 0.5240 | 0.2161 | 0.6796 | 10 of 13 | baseline_persistence | 0.5365 | no |
| regression | with_spike | elastic_net | rmse | 0.0668 | 0.1174 | 0.0709 | 0.1746 | 2 of 4 | baseline_train_mean | 0.1380 | yes |
| regression | non_spike | elastic_net | rmse | 0.0643 | 0.1230 | 0.0688 | 0.1859 | 3 of 4 | baseline_train_mean | 0.1400 | yes |
<!-- END GENERATED -->

</details>

After the course deadline we tried three more ideas: a [kernel perceptron](docs/models/perceptron/KERNEL_EXPERIMENT.md), [transfer learning from 10 other funds](docs/models/transfer_learning/EXPERIMENT.md) and a [Log-HAR model](docs/models/log_har/EXPERIMENT.md). None gave a clear improvement. The test set had already been opened by then, so they are reported separately from the main results.

## Run it

You need Windows, Git and Python 3.14. The raw data is included.

```bat
git clone https://github.com/Witchaya-Dithiphan/QQQ-Volatility-Forecasting.git
cd QQQ-Volatility-Forecasting
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

rem Build the datasets, then build them again in a separate folder as proof they are repeatable
.\.venv\Scripts\python.exe -m src.run_data_pipeline --overwrite-generated
.\.venv\Scripts\python.exe -m src.run_data_pipeline --output-root "tmp\phase1-reproduction" --overwrite-generated

rem Find spikes and build the two training sets
.\.venv\Scripts\python.exe -m src.run_spike_analysis --reproduced-root "tmp\phase1-reproduction" --overwrite-generated

rem Run the tests (about 10 minutes)
.\.venv\Scripts\python.exe -m pytest -q
```

The trained models and their results are in the repository, so the [notebooks](notebooks/) can be read without training anything. Commands for training and reports are in the [runbook](docs/guides/RUNBOOK.md) (Thai).

## Limitations

- **Small effective sample.** Targets on neighbouring days share four of their five days, so 373 test rows hold far less independent information. The intervals account for this, which is why they are wide.
- **One fund, one period.** The results may not hold for other assets or years.
- **The spike comparison is not a clean experiment.** Removing spikes also removes rows and changes the share of high-volatility days.
- **Batch and local.** The pipeline runs by hand on a fixed file, with no scheduler or database. Poom's [BTC Trading Data Platform](https://github.com/Witchaya-Dithiphan/btc-trading-data-platform) covers those.
- **Windows only.** Stored fingerprints depend on Windows line endings.

## Repository

| Path | What is there |
|---|---|
| [`src/`](src/) | The data pipeline |
| [`src/ml/`](src/ml/) | Models, training, evaluation and the test-set lock |
| [`tests/`](tests/) | Automated tests |
| [`data/`](data/) | The raw snapshot and its manifest |
| [`outputs/`](outputs/) | Saved models, scores, reports and figures |
| [`notebooks/`](notebooks/) | Data exploration and results, step by step |
| [`docs/`](docs/README.md) | Documentation index |
| [`deliverables/`](deliverables/) | Course [report](deliverables/report-pdf.pdf) and slides (Thai) |

scikit-learn and XGBoost are used only to check that the NumPy models give matching results.

## Team

A two-person project for the Machine Learning course at KMITL, Thailand.

| | Main work |
|---|---|
| [Poom (Witchaya Dithiphan)](https://github.com/Witchaya-Dithiphan) | Data pipeline: cleaning, features, targets, splitting, spike detection and snapshot checks. Decision tree, random forest and kernel perceptron |
| [Chern](https://github.com/Nonnnchun) | The other models, training framework, evaluation, test-set lock, data audit and report |

This is a study project, not investment advice.
