"""
config.py — Project Configuration and Path Management
======================================================
Centralizes all project paths, constants, and configuration parameters.
This ensures consistency across all modules and avoids hard-coded paths.

Key Guarantees:
  1. Explicit, deterministic dataset paths (no selection by file size).
  2. Complete separation of legacy Phase 1–8 datasets from synthetic 2026 datasets.
  3. Strict isolation of raw, processed, final, and audit directories.
  4. Full backward-compatibility: legacy Phase 1–8 pipelines remain 100% reproducible.
  5. Guaranteed preservation: no existing models or reports are overwritten.
"""

import os
from pathlib import Path


# =============================================================================
# Project Root and Core Directory Paths
# =============================================================================

# Project root is two levels up from this file (src/config.py -> project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Base directories
DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DATA_DIR = DATASET_DIR  # Alias for backward-compatibility
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"
CONFIGS_DIR = PROJECT_ROOT / "configs"
ARCHIVE_DIR = PROJECT_ROOT / "archive"

# =============================================================================
# Legacy Datasets & Archive Paths (Phase 1–8 Preservation)
# =============================================================================

LEGACY_DATASET_DIR = ARCHIVE_DIR / "legacy_datasets"
LEGACY_RAW_CSV = DATASET_DIR / "upi_transactions.csv"
LEGACY_ARCHIVED_RAW_CSV = LEGACY_DATASET_DIR / "upi_transactions.csv"

# =============================================================================
# Research-Grade Synthetic 2026 Architecture Paths
# =============================================================================

SYNTHETIC_2026_DIR = DATASET_DIR / "synthetic_2026"
SYNTHETIC_2026_RAW_DIR = SYNTHETIC_2026_DIR / "raw"
SYNTHETIC_2026_PROCESSED_DIR = SYNTHETIC_2026_DIR / "processed"
SYNTHETIC_2026_FINAL_DIR = SYNTHETIC_2026_DIR / "final"
SYNTHETIC_2026_AUDIT_DIR = SYNTHETIC_2026_DIR / "audit"

SYNTHETIC_2026_RAW_CSV = SYNTHETIC_2026_RAW_DIR / "upi_synthetic_200k.csv"
SYNTHETIC_2026_FINAL_CSV = SYNTHETIC_2026_FINAL_DIR / "upi_synthetic_200k_features.csv"
SYNTHETIC_2026_AUDIT_METRICS = SYNTHETIC_2026_AUDIT_DIR / "simulation_audit_metrics.json"

DATASET_CONFIG_PATH = CONFIGS_DIR / "dataset_config.json"

# Simulation framework directories
SIMULATION_DIR = PROJECT_ROOT / "simulation"
SIMULATION_GENERATORS_DIR = SIMULATION_DIR / "generators"
SIMULATION_SCENARIOS_DIR = SIMULATION_DIR / "fraud_scenarios"
SIMULATION_FEATURES_DIR = SIMULATION_DIR / "feature_engineering"
SIMULATION_VALIDATORS_DIR = SIMULATION_DIR / "validators"

# Ensure all managed directories exist
for directory in [
    DATASET_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    FIGURES_DIR,
    REPORTS_DIR,
    CONFIGS_DIR,
    ARCHIVE_DIR,
    LEGACY_DATASET_DIR,
    SYNTHETIC_2026_DIR,
    SYNTHETIC_2026_RAW_DIR,
    SYNTHETIC_2026_PROCESSED_DIR,
    SYNTHETIC_2026_FINAL_DIR,
    SYNTHETIC_2026_AUDIT_DIR,
    SIMULATION_DIR,
    SIMULATION_GENERATORS_DIR,
    SIMULATION_SCENARIOS_DIR,
    SIMULATION_FEATURES_DIR,
    SIMULATION_VALIDATORS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Dataset Column Identification Candidates
# =============================================================================

# Potential fraud label column names (checked in order of priority)
FRAUD_LABEL_CANDIDATES = [
    "isFraud",
    "is_fraud",
    "fraud",
    "Fraud",
    "label",
    "Label",
    "target",
    "Target",
    "Class",
    "class",
    "isFlaggedFraud",
    "is_flagged_fraud",
]

# Common transaction amount column names
AMOUNT_COLUMN_CANDIDATES = [
    "amount",
    "Amount",
    "transaction_amount",
    "transactionAmount",
    "txn_amount",
    "value",
]

# Common timestamp column names
TIMESTAMP_COLUMN_CANDIDATES = [
    "timestamp",
    "Timestamp",
    "date",
    "Date",
    "transaction_date",
    "transactionDate",
    "datetime",
    "DateTime",
    "step",
    "Step",
]

# Common user/account identifier column names
USER_ID_CANDIDATES = [
    "nameOrig",
    "nameDest",
    "sender",
    "receiver",
    "user_id",
    "account_id",
    "customer_id",
    "sender_id",
    "receiver_id",
    "from_account",
    "to_account",
]


# =============================================================================
# Random Seed & Split Ratios (Reproducibility)
# =============================================================================

RANDOM_STATE = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# =============================================================================
# Display Configuration
# =============================================================================

PANDAS_MAX_COLUMNS = None
PANDAS_MAX_ROWS = 20
PANDAS_DISPLAY_WIDTH = 200


# =============================================================================
# Dataset Path Resolvers (Strict, Deterministic, Size-Independent)
# =============================================================================

def get_dataset_path(mode="active"):
    """
    Get the path to the raw dataset CSV file with strict deterministic priority.
    NEVER selects files based on file size or wildcard globbing.
    Prevents any intermediate phase artifact (e.g., phase4_train_smotenc.csv)
    from being mistakenly identified as raw transaction data.

    Resolution order:
      1. Environment variable UPI_DATASET_PATH (if set and file exists)
      2. Active dataset path: dataset/upi_transactions.csv (if exists)
      3. Archived legacy path: archive/legacy_datasets/upi_transactions.csv (if exists)

    Args:
        mode (str): 'active' (default) or 'archive'.

    Returns:
        Path: Path to the verified raw dataset CSV file, or None if not found.
    """
    env_override = os.environ.get("UPI_DATASET_PATH")
    if env_override:
        p = Path(env_override)
        if p.exists() and p.is_file():
            return p

    if mode == "archive":
        if LEGACY_ARCHIVED_RAW_CSV.exists():
            return LEGACY_ARCHIVED_RAW_CSV

    if LEGACY_RAW_CSV.exists():
        return LEGACY_RAW_CSV

    if LEGACY_ARCHIVED_RAW_CSV.exists():
        return LEGACY_ARCHIVED_RAW_CSV

    return None


def get_synthetic_2026_dataset_path(stage="raw"):
    """
    Returns the explicit path for the research-grade 200k synthetic 2026 dataset.

    Args:
        stage (str): 'raw', 'processed', 'final', or 'audit'.

    Returns:
        Path: Explicit path to the target synthetic dataset file or directory.
    """
    if stage == "raw":
        return SYNTHETIC_2026_RAW_CSV
    elif stage == "processed":
        return SYNTHETIC_2026_PROCESSED_DIR
    elif stage == "final":
        return SYNTHETIC_2026_FINAL_CSV
    elif stage == "audit":
        return SYNTHETIC_2026_AUDIT_METRICS
    else:
        raise ValueError(f"Unknown synthetic_2026 stage: '{stage}'. Expected 'raw', 'processed', 'final', or 'audit'.")


def get_legacy_artifact_path(filename: str) -> Path:
    """
    Deterministically resolves the path to a legacy Phase 1–8 artifact.
    Guarantees that existing Phase 1–8 pipelines remain 100% reproducible
    whether files reside in dataset/ or archive/legacy_datasets/.

    Args:
        filename (str): Name of the CSV or pickle file (e.g. 'phase4_val.csv').

    Returns:
        Path: Path to existing file in dataset/ or archive/legacy_datasets/.
    """
    active = DATASET_DIR / filename
    if active.exists():
        return active
    archived = LEGACY_DATASET_DIR / filename
    if archived.exists():
        return archived
    return active


def find_column(df, candidates):
    """
    Find the first matching column name from a list of candidates.

    Args:
        df: pandas DataFrame
        candidates: list of potential column names

    Returns:
        str: matched column name, or None
    """
    for col in candidates:
        if col in df.columns:
            return col
    return None
