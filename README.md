<div align="center">

# UARP: Utility-Aware Retention for Time-Series Telemetry

### Retain the data that matters when storage is limited.

An experimental framework for evaluating bounded-buffer retention policies on labelled time-series data, with downstream anomaly-detection performance used to assess the value of retained samples.

[Methodology](#experimental-protocol) · [Setup](#getting-started) · [Configuration](#configuration) · [Outputs](#outputs)

</div>

---

## Overview

Time-series monitoring systems can generate more telemetry than an edge device or bounded buffer can store. Conventional eviction strategies such as FIFO and LRU use arrival order or access history, but these signals do not necessarily reflect the analytical value of a sample.

UARP investigates whether utility-aware retention can preserve samples that are more useful for downstream monitoring and anomaly detection.

The framework compares multiple retention strategies and evaluates the retained data by training downstream detectors on the buffer and testing them on a later, held-out period.

## Retention Policies

The current implementation includes:

- FIFO
- LIFO
- Random eviction
- Reservoir sampling
- Time-stratified retention
- A-Res weighted reservoir sampling
- Value-biased retention
- Utility-aware retention
- Stratified utility retention
- Tuned utility-aware retention

## Evaluation

The experiment evaluates more than the number of anomalies retained. It also measures how well the retained buffer supports downstream detectors.

Depending on the configured run, outputs include:

- Anomaly recall and event coverage
- Wasserstein distribution distance
- Isolation Forest AUPRC
- Random Forest AUPRC
- Robust-z F1
- Performance relative to the full stream
- Runtime and system measurements
- Ablation and statistical-significance results

## Experimental Protocol

The stream is divided chronologically:

| Partition | Share | Purpose |
|---|---:|---|
| Stream (S) | 60% | Policies process the incoming stream |
| Validation (V) | 15% | Utility-weight tuning |
| Test (T) | 25% | Final downstream evaluation |

The policy does not receive test labels. Scalers and downstream detectors are fitted using retained training-stream data, and the held-out test period is reserved for final evaluation.

A sample's anomaly, deviation, and rarity components are computed at arrival and frozen; the recency component decays with age. This is a design choice of the current implementation.

## Getting Started

### Requirements

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/blank-josh/uarp-telemetry-retention.git
cd uarp-telemetry-retention

python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Add a Dataset

The default configuration uses the SKAB dataset. Download and extract the dataset into:

```text
data/
└── skab/
    └── ... CSV files ...
```

CSV files are discovered recursively under the configured dataset directory.

An optional pump-sensor dataset can be placed at:

```text
data/pump/sensor.csv
```

Review `config.py` to confirm dataset paths, timestamp columns, label columns, positive label values, feature selection, and the datasets selected for a run.

### Run Experiments

Quick smoke test:

```bash
python run_all.py --fast
```

Full configured experiment:

```bash
python run_all.py
```

Run selected datasets:

```bash
python run_all.py --dataset skab
```

The full run uses the seed count and experiment settings defined in `config.py`. Review those settings before starting longer experiments.

## Configuration

Most experiment settings are centralized in `config.py`, including:

- Dataset selection and file locations
- Timestamp and label column names
- Feature selection and excluded leakage-prone columns
- Chronological split ratios
- Retention buffer ratios
- Random seeds and experiment controls
- Utility scorer and policy weights

This keeps dataset-specific adjustments separate from the main experiment runner.

## Outputs

Results are written under `results/<dataset>/`. Depending on the experiment, generated artifacts include:

- `runs_all.csv` — individual experiment runs
- `metrics_main.csv` and `metrics_by_K.csv` — aggregated metrics
- `ablation.csv` — utility-component ablation results
- `weight_tuning.csv` — validation tuning output
- `significance.csv` — statistical comparisons
- `systems.csv` — system/runtime measurements
- `results.json` and `RESULTS_SUMMARY.txt` — structured and text summaries
- `fig_*.png` — generated plots

## Reproducibility and Limitations

- Dataset files are not bundled; obtain them from their respective sources and follow their terms.
- The configured access and scoring assumptions are experimental choices, not evidence of production access patterns.
- Results depend on dataset selection, configuration, random seeds, and downstream detector settings.
- Retention quality on a benchmark does not by itself establish suitability for a deployed edge system.

## Contributing

Issues, methodological feedback, and pull requests are welcome. Please document changes to the experimental protocol so results remain interpretable.

## License

No license is currently specified in this repository. Unless a license is added, standard copyright restrictions apply.
