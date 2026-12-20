<div align="center">

# UARP: Utility-Aware Retention for Telemetry Streams

### A project exploring practical engineering and software solutions.

> Evaluating bounded-buffer retention policies by their effect on downstream anomaly detection.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![IoT](https://img.shields.io/badge/Domain-IoT%20Telemetry-0F9D58)](#overview) [![Research](https://img.shields.io/badge/Project-Research-6A5ACD)](#experimental-protocol)

[Overview](#overview) • [Retention Policies](#retention-policies) • [Experiments](#experimental-protocol) • [Setup](#getting-started)

</div>
P: Utility-Aware Retention for Telemetry Streams

> Evaluating bounded-buffer retention policies by their effect on downstream anomaly detection.

UARP studies how a telemetry buffer's retention strategy affects the quality of models trained on the samples that survive eviction. Instead of measuring retained record utility alone, the project carries retained samples forward into downstream anomaly and classification detectors.

## Retention policies

The documented experiment compares:

- FIFO and LIFO
- Random eviction
- Reservoir sampling and time-stratified retention
- A-Res weighted reservoir sampling
- ValueBiased and UtilityAware policies
- StratifiedUtility and UtilityAware-Tuned variants

## Downstream evaluation

For each policy, the retained buffer is used to train downstream detectors, including:

- Isolation Forest
- Random Forest
- Robust z-score baseline

The detectors are evaluated on a later held-out period. The experiment uses chronological stream, validation, and test partitions to reduce temporal leakage.

## Dataset setup

The primary dataset configured in the project is SKAB. An optional pump-sensor dataset can also be configured. The tracked `data/skab/` and `data/pump/` folders are placeholders; the actual datasets are not included and must be obtained separately.

Expected layout:

```text
data/
├── skab/             # Extracted SKAB dataset files
└── pump/
    └── sensor.csv    # Optional second dataset
```

Dataset paths, column names, and label values are configured in `config.py` under `DATASET_CONFIGS`. Dataset selection is controlled through `DATASETS` or the command-line interface.

## Installation

Python 3.10+ is recommended.

```bash
git clone https://github.com/blank-josh/uarp-telemetry-retention.git
cd uarp-telemetry-retention
python -m venv .venv

# Windows
.venv\\Scripts\\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Run

Quick smoke test:

```bash
python run_all.py --fast
```

Full experiment suite:

```bash
python run_all.py
```

The full run is documented as a multi-seed evaluation across buffer sizes, ablations, tuning, and timing. It may be computationally intensive.

## Evaluation protocol

The documented safeguards include:

- Chronological split into stream (60%), validation (15%), and test (25%) periods.
- Retention policies are label-free and do not receive target labels.
- Scalers and detectors are fitted using retained data only.
- The final test period is reserved for final evaluation.
- Importance-related components are computed at arrival and frozen; the recency term decays with age.

## Outputs

The project documents CSV, JSON, LaTeX table, log, and plot outputs under `results/<dataset>/`, including main metrics, per-capacity metrics, ablations, weight tuning, significance tests, and per-run records.

## Methodological safeguards

- Keep target labels out of the retention policy.
- Preserve chronological ordering and do not tune against the final test period.
- Report dataset, buffer size, seed, and policy configuration alongside metrics.
- Rerun the experiment suite before quoting performance values.

## License

No license file is currently listed. Add an explicit license before granting reuse or redistribution rights.
