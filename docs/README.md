# Documentation

Start with the [project README](../README.md) for the overview and results. The project was written for a Thai university course, so the detailed documents are in Thai. The pages marked English cover what most visitors need.

## Where to start

| You want to | Read | Language |
|---|---|---|
| Understand the project in a few minutes | [README](../README.md) | English |
| Review the data engineering | [Data pipeline](DATA_PIPELINE.md) | English |
| See the results with charts | Notebooks [03](../notebooks/03_regression.ipynb), [04](../notebooks/04_classification.ipynb), [05](../notebooks/05_results_comparison.ipynb), [06](../notebooks/06_spike_analysis.ipynb) | Thai |
| Run the code or fix a setup problem | [Runbook](guides/RUNBOOK.md) | Thai |
| Learn everything from zero | [Project guide](guides/PROJECT_GUIDE_TH.md) | Thai |
| Read the full course report | [Report (PDF)](../deliverables/report-pdf.pdf) | Thai |

## All documents

| Document | What is in it |
|---|---|
| **Design** | |
| [Architecture](design/ARCHITECTURE.md) | Structure of `src/ml/` and the reasons behind each design decision |
| [Model cards](design/MODEL_CARDS.md) | Equations, settings tried and results for all 19 models |
| **Data audit** (11 October 2026) | |
| [Pipeline audit](audit/DATA_PIPELINE_AUDIT.md) | Findings, evidence and fixes |
| [Data flow](audit/DATA_FLOW.md) | Row counts at every step |
| [Path audit](audit/PATH_AUDIT.md) | File paths, line endings and checksums |
| [File inventory](audit/FILE_INVENTORY.md) | Every file and its audit result |
| **Models** | |
| [Progress index](models/PROGRESS_INDEX.md) | Status of the 19 models and how closely they match the reference libraries |
| [Model notes](models/README.md) | How each model's development notes are organised |
| [Kernel perceptron](models/perceptron/KERNEL_EXPERIMENT.md) | Later experiment |
| [Transfer learning](models/transfer_learning/EXPERIMENT.md) | Later experiment: Transformer and GRU pretrained on 10 other funds |
| [Log-HAR](models/log_har/EXPERIMENT.md) | Later experiment for the regression task |
| **Report source** | |
| [Report draft](report/REPORT_DRAFT.md) | Source text of the course report |
| [Traceability](report/TRACEABILITY.md) | Course requirements matched to evidence |
| [Building the report](report/README.md) | How the Word and PDF files are made |
| [Previous report format](archive/REPORT_DRAFT_previous_format.md) | Archived draft |

The README figures are drawn from the saved results by [`images/make_figures.py`](images/make_figures.py).
