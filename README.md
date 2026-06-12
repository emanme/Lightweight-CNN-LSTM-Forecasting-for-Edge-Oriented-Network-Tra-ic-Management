# Network Traffic Prediction Research Pipeline

Reproducible experimental pipeline for:

**Lightweight CNN--LSTM Forecasting for Edge-Oriented Network Traffic Management**

The legacy v1 pipeline remains in `../` (parent folder). This research pipeline adds dataset auditing, simple baselines, richer metrics, fairer simulation, expanded edge analysis, and auto-generated research summaries.

## Quick Start (macOS)

```bash
cd network_prediction_research/research
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp ../data/traffic_timeseries.csv data/traffic_timeseries.csv   # if needed
python main.py
```

On Python 3.14, `requirements.txt` installs `tf-nightly` automatically.

## How to Run Experiments

```bash
python main.py --mode all          # Core pipeline (~30-60 min): baselines, proposed, ablation, edge, sim
python main.py --mode extended     # Phase-2 extras (~1-2 hr): cross-day, 5-seed stability, significance, edge TFLite bench
python main.py --mode baselines    # Simple + ARIMA + DL baselines only
python main.py --mode proposed     # Proposed model only
python main.py --mode ablation     # Proposed + ablation study
python main.py --mode edge         # Edge efficiency (all models)
python main.py --mode simulation   # Allocation simulation
python main.py --mode lookback     # Lookback sensitivity (optional, slower)
python main.py --mode seeds        # Multi-seed stability only
python main.py --mode crossday     # Cross-day eval only
python main.py --mode synthetic30d # 30-day synthetic extension eval (secondary)
python main.py --mode edgehw       # Merge physical Pi/Orange Pi TFLite benchmarks
python main.py --mode auditdataset # Dataset duration audit from timestamps
python main.py --mode checkpaper   # Manuscript consistency check
python main.py --no-cache          # Rebuild preprocessing cache
```

## Dataset Duration Audit

The primary dataset is the real three-day capture (`data/traffic_timeseries.csv`).

```bash
python main.py --mode auditdataset
```

Outputs:

- `results/tables/dataset_duration_audit.csv`
- `results/tables/dataset_temporal_split.csv`
- `results/logs/dataset_duration_report.txt`

## Synthetic 30-Day Extension (Secondary)

To build and evaluate a **synthetic 30-day extension** (honest secondary track, not real field data):

```bash
python main.py --mode synthetic30d
```

Outputs:

- `data/traffic_timeseries_30d_synthetic.csv`
- `results/logs/synthetic_30d_metadata.json`
- `results/tables/synthetic_30d_results.csv`
- `results/tables/dataset_summary_synthetic_30d.csv`

## Physical Edge Device Benchmark

See [docs/edge_device_benchmark.md](docs/edge_device_benchmark.md) for Raspberry Pi 4 and Orange Pi 5 setup.

```bash
# On each physical board:
python3 scripts/benchmark_tflite_physical.py \
  --device-name "Raspberry Pi 4 (4GB, ARM64)" \
  --model proposed_fp32.tflite

# On workstation after filling edge_device_benchmark_manual.csv:
python main.py --mode edgehw
```

## Input Data

Place your file at:

`data/traffic_timeseries.csv`

## Output Locations

| Folder | Contents |
|---|---|
| `results/tables/` | All CSV result tables |
| `results/charts/` | Publication PNG charts |
| `results/models/` | Trained models and scalers |
| `results/logs/` | Audit reports, summaries, errors |

## Models Compared

**Simple baselines:** Persistence, Rolling Mean, EMA, Ridge Regression, Random Forest

**Classical / deep:** ARIMA, LSTM, CNN-LSTM, Transformer, Proposed CNN-LSTM

## Honest Results Policy

- All tables are generated from actual program output — never manually edited.
- If LSTM or a simple baseline performs better than the proposed model, that is reported clearly.
- Simulation results are **analytical** based on extracted traffic demand — not real deployment measurements.

## Key Pipeline Outputs

- `dataset_summary.csv`, `dataset_duration_audit.csv`, `dataset_temporal_split.csv`
- `selected_features.csv`, `baseline_validation_selection.csv`
- `lookback_sensitivity_results.csv` (with `--mode lookback`)
- `allocation_policy_comparison.csv`, `safety_factor_sensitivity.csv`
- `dataset_report.txt`, `dataset_duration_report.txt`, `ablation_interpretation.txt`, `edge_environment.txt`
- `tflite_export_errors.txt`, `final_research_summary.txt`, `simulation_log.txt`
- `synthetic_30d_results.csv`, `dataset_summary_synthetic_30d.csv` (with `--mode synthetic30d`)
- `edge_device_benchmark_manual.csv` template for physical Pi / Orange Pi rows
- Charts: error distribution, accuracy vs size/time, lookback, allocation policies, safety factor trade-off

## Configuration

Edit `src/config.py` for lookback, split ratios, epochs, safety factors, and tuning grids.
