"""Central configuration for the network traffic prediction research pipeline."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "traffic_timeseries.csv"
SYNTHETIC_30D_PATH = PROJECT_ROOT / "data" / "traffic_timeseries_30d_synthetic.csv"
SYNTHETIC_DAYS = 30
SYNTHETIC_NOISE_STD = 0.05
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
CHARTS_DIR = RESULTS_DIR / "charts"
MODELS_DIR = RESULTS_DIR / "models"
LOGS_DIR = RESULTS_DIR / "logs"

# Reproducibility
SEED = 42
STABILITY_SEEDS = [42, 123, 456, 789, 2024]

# Time-series settings
LOOKBACK = 30
HORIZON = 1
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Minimum rows required for reliable deep learning benchmarking
MIN_ROWS_FOR_DL = LOOKBACK + HORIZON + 100
NEAR_ZERO_THROUGHPUT_MBPS = 0.01

# Simple baseline tuning grids
ROLLING_WINDOWS = [3, 5, 10, 20]
EMA_ALPHAS = [0.1, 0.2, 0.3, 0.5, 0.7]
LOOKBACK_GRID = [5, 10, 20, 30]
SAFETY_FACTORS = [1.00, 1.05, 1.10, 1.20]

# Feature columns to use if available in the dataset
PREFERRED_FEATURE_COLUMNS = [
    "packets",
    "bytes",
    "avg_packet_size",
    "std_packet_size",
    "max_packet_size",
    "min_packet_size",
    "unique_src_ips",
    "unique_dst_ips",
    "tcp_packets",
    "udp_packets",
    "icmp_packets",
    "other_packets",
    "tcp_ratio",
    "udp_ratio",
    "icmp_ratio",
    "src_port_entropy",
    "dst_port_entropy",
    "interarrival_mean_ms",
    "interarrival_std_ms",
    "throughput_mbps",
    "burst_indicator",
]

PRIMARY_TARGET = "target_next_throughput_mbps"
FALLBACK_TARGET = "throughput_mbps"
THROUGHPUT_FEATURE = "throughput_mbps"

# Normalization
SCALER_TYPE = "standard"

# Proposed model (optimized CNN-LSTM)
PROPOSED_MODEL_NAME = "Proposed CNN-LSTM"
LEGACY_HYBRID_VARIANT = "Ablation: Legacy CNN-LSTM-Transformer"
PROPOSED_CONV_FILTERS = 32
PROPOSED_LSTM_UNITS = 32
PROPOSED_DROPOUT = 0.2
PROPOSED_DENSE_UNITS = 16
PROPOSED_USE_BN = False
PROPOSED_USE_MAXPOOL = True

# Deep learning training
EPOCHS = 50
BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 10
LEARNING_RATE = 0.001

# ARIMA baseline
ARIMA_ORDER = (2, 1, 2)

# Inference benchmarking
INFERENCE_WARMUP_RUNS = 5
INFERENCE_TIMED_RUNS = 50
EDGE_WARMUP_RUNS = 3
EDGE_TIMED_RUNS = 10

# Simulation settings
SIMULATION_SAFETY_FACTOR = 1.10
ROLLING_WINDOW = 5

# Sklearn baselines
RIDGE_ALPHA = 1.0
RF_N_ESTIMATORS = 100

# Output table paths
FORECASTING_TABLE = TABLES_DIR / "model_forecasting_results.csv"
ABLATION_TABLE = TABLES_DIR / "ablation_results.csv"
EDGE_EFFICIENCY_TABLE = TABLES_DIR / "edge_efficiency_results.csv"
PROJECT_SIM_TABLE = TABLES_DIR / "project_vs_no_project_results.csv"
PROJECT_IMPROVEMENT_TABLE = TABLES_DIR / "project_improvement_summary.csv"
DATASET_SUMMARY_TABLE = TABLES_DIR / "dataset_summary.csv"
SELECTED_FEATURES_TABLE = TABLES_DIR / "selected_features.csv"
BASELINE_SELECTION_TABLE = TABLES_DIR / "baseline_validation_selection.csv"
LOOKBACK_SENSITIVITY_TABLE = TABLES_DIR / "lookback_sensitivity_results.csv"
ALLOCATION_POLICY_TABLE = TABLES_DIR / "allocation_policy_comparison.csv"
SAFETY_FACTOR_TABLE = TABLES_DIR / "safety_factor_sensitivity.csv"
FORECAST_DIAGNOSTICS_TABLE = TABLES_DIR / "forecast_allocation_diagnostics.csv"
SEED_STABILITY_TABLE = TABLES_DIR / "seed_stability_results.csv"
SEED_STABILITY_SUMMARY_TABLE = TABLES_DIR / "seed_stability_summary.csv"
SIGNIFICANCE_TABLE = TABLES_DIR / "significance_tests.csv"
CROSS_DAY_TABLE = TABLES_DIR / "cross_day_results.csv"
EDGE_DEVICE_TABLE = TABLES_DIR / "edge_device_benchmark.csv"
EDGE_DEVICE_MANUAL_TABLE = TABLES_DIR / "edge_device_benchmark_manual.csv"
TFLITE_EXPORT_TABLE = TABLES_DIR / "tflite_export_results.csv"
SYNTHETIC_30D_RESULTS_TABLE = TABLES_DIR / "synthetic_30d_results.csv"
SYNTHETIC_30D_SUMMARY_TABLE = TABLES_DIR / "dataset_summary_synthetic_30d.csv"
DATASET_DURATION_AUDIT_TABLE = TABLES_DIR / "dataset_duration_audit.csv"
DATASET_TEMPORAL_SPLIT_TABLE = TABLES_DIR / "dataset_temporal_split.csv"

# Physical edge devices expected for paper table (manual benchmark CSV)
PHYSICAL_EDGE_DEVICES = [
    "Raspberry Pi 4 (4GB, ARM64)",
    "Orange Pi 5 (ARM64)",
]

# Log paths
DATASET_REPORT_LOG = LOGS_DIR / "dataset_report.txt"
DATASET_DURATION_REPORT = LOGS_DIR / "dataset_duration_report.txt"
ABLATION_INTERPRETATION_LOG = LOGS_DIR / "ablation_interpretation.txt"
EDGE_ENVIRONMENT_LOG = LOGS_DIR / "edge_environment.txt"
TFLITE_ERRORS_LOG = LOGS_DIR / "tflite_export_errors.txt"
FINAL_SUMMARY_LOG = LOGS_DIR / "final_research_summary.txt"
SIMULATION_LOG = LOGS_DIR / "simulation_log.txt"
SYNTHETIC_30D_METADATA_PATH = LOGS_DIR / "synthetic_30d_metadata.json"
MANUSCRIPT_CONSISTENCY_REPORT = LOGS_DIR / "manuscript_consistency_report.txt"

# Bootstrap sources for dataset copy
REPO_DATA_FALLBACKS = [
    PROJECT_ROOT.parent / "data" / "traffic_timeseries.csv",
    PROJECT_ROOT.parent.parent / "data" / "traffic_timeseries.csv",
]
