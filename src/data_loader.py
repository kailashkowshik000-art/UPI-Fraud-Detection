"""
data_loader.py — Dataset Loading, Inspection, and Summary
==========================================================
Phase 1: Loads the CSV dataset, performs comprehensive inspection,
identifies columns, data types, missing values, duplicates, class
distribution, and generates a detailed dataset summary report.

This module does NOT assume anything about the dataset structure.
It discovers the schema dynamically and reports findings.
"""

import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path

# Fix Windows console encoding for Unicode output
if os.name == "nt":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.config import (
    DATASET_DIR,
    REPORTS_DIR,
    FRAUD_LABEL_CANDIDATES,
    AMOUNT_COLUMN_CANDIDATES,
    TIMESTAMP_COLUMN_CANDIDATES,
    USER_ID_CANDIDATES,
    PANDAS_MAX_COLUMNS,
    PANDAS_DISPLAY_WIDTH,
    find_column,
    get_dataset_path,
)

# Configure pandas display
pd.set_option("display.max_columns", PANDAS_MAX_COLUMNS)
pd.set_option("display.width", PANDAS_DISPLAY_WIDTH)


def load_dataset(filepath=None):
    """
    Load the dataset from a CSV file.
    
    Args:
        filepath: Optional explicit path. If None, auto-detects from dataset/.
        
    Returns:
        pd.DataFrame: Loaded dataset.
        
    Raises:
        FileNotFoundError: If no CSV file is found.
    """
    if filepath is None:
        filepath = get_dataset_path()
    
    if filepath is None:
        print("\n" + "=" * 70)
        print("ERROR: No CSV dataset found in the 'dataset/' directory.")
        print("=" * 70)
        print("\nPlease place your UPI transaction CSV file in:")
        print(f"  {DATASET_DIR}")
        print("\nExpected: A CSV file with transaction records.")
        print("=" * 70)
        sys.exit(1)
    
    filepath = Path(filepath)
    print(f"\n{'=' * 70}")
    print(f"Loading dataset: {filepath.name}")
    print(f"Full path: {filepath}")
    print(f"File size: {filepath.stat().st_size / (1024 * 1024):.2f} MB")
    print(f"{'=' * 70}")
    
    df = pd.read_csv(filepath)
    print(f"Dataset loaded successfully: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    return df


def inspect_columns(df):
    """
    Inspect all columns: names, data types, non-null counts, unique values.
    
    Args:
        df: pandas DataFrame
        
    Returns:
        pd.DataFrame: Column inspection summary.
    """
    print(f"\n{'=' * 70}")
    print("COLUMN INSPECTION")
    print(f"{'=' * 70}")
    
    inspection = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.values,
        "Non-Null Count": df.notnull().sum().values,
        "Null Count": df.isnull().sum().values,
        "Null %": (df.isnull().sum().values / len(df) * 100).round(2),
        "Unique Values": df.nunique().values,
        "Sample Value": [df[col].dropna().iloc[0] if df[col].notnull().any() else "N/A" for col in df.columns],
    })
    
    print(inspection.to_string(index=False))
    return inspection


def check_fraud_label(df):
    """
    Check whether a fraud-label column exists in the dataset.
    
    Args:
        df: pandas DataFrame
        
    Returns:
        tuple: (column_name, found_flag)
    """
    print(f"\n{'=' * 70}")
    print("FRAUD LABEL DETECTION")
    print(f"{'=' * 70}")
    
    fraud_col = find_column(df, FRAUD_LABEL_CANDIDATES)
    
    if fraud_col is not None:
        print(f"✓ Fraud label column found: '{fraud_col}'")
        print(f"\nValue distribution:")
        value_counts = df[fraud_col].value_counts()
        for val, count in value_counts.items():
            pct = count / len(df) * 100
            print(f"  {val}: {count:>10,} ({pct:.4f}%)")
        
        # Check if binary
        unique_vals = df[fraud_col].unique()
        if set(unique_vals).issubset({0, 1}):
            n_fraud = df[fraud_col].sum()
            n_genuine = len(df) - n_fraud
            imbalance_ratio = n_genuine / max(n_fraud, 1)
            print(f"\n  Genuine transactions : {n_genuine:>10,}")
            print(f"  Fraudulent transactions: {n_fraud:>10,}")
            print(f"  Imbalance ratio (genuine:fraud): {imbalance_ratio:.1f}:1")
        
        return fraud_col, True
    else:
        print("✗ No fraud label column detected.")
        print(f"  Searched for: {FRAUD_LABEL_CANDIDATES}")
        print("  → Manual labeling or unsupervised approach may be needed.")
        return None, False


def check_missing_values(df):
    """
    Analyze missing values in the dataset.
    
    Args:
        df: pandas DataFrame
        
    Returns:
        pd.Series: Missing value counts per column.
    """
    print(f"\n{'=' * 70}")
    print("MISSING VALUE ANALYSIS")
    print(f"{'=' * 70}")
    
    missing = df.isnull().sum()
    total_missing = missing.sum()
    total_cells = df.shape[0] * df.shape[1]
    
    if total_missing == 0:
        print("✓ No missing values found in the dataset.")
    else:
        print(f"✗ Total missing values: {total_missing:,} out of {total_cells:,} cells "
              f"({total_missing / total_cells * 100:.4f}%)")
        print("\nColumns with missing values:")
        missing_cols = missing[missing > 0].sort_values(ascending=False)
        for col, count in missing_cols.items():
            pct = count / len(df) * 100
            print(f"  {col}: {count:,} ({pct:.2f}%)")
    
    return missing


def check_duplicates(df):
    """
    Check for duplicate records in the dataset.
    
    Args:
        df: pandas DataFrame
        
    Returns:
        int: Number of duplicate rows.
    """
    print(f"\n{'=' * 70}")
    print("DUPLICATE RECORD ANALYSIS")
    print(f"{'=' * 70}")
    
    n_duplicates = df.duplicated().sum()
    
    if n_duplicates == 0:
        print("✓ No duplicate records found.")
    else:
        pct = n_duplicates / len(df) * 100
        print(f"✗ Found {n_duplicates:,} duplicate records ({pct:.2f}%)")
    
    return n_duplicates


def identify_key_columns(df):
    """
    Identify key columns: amount, timestamp, user identifiers.
    
    Args:
        df: pandas DataFrame
        
    Returns:
        dict: Mapping of column roles to column names.
    """
    print(f"\n{'=' * 70}")
    print("KEY COLUMN IDENTIFICATION")
    print(f"{'=' * 70}")
    
    key_columns = {}
    
    # Amount column
    amount_col = find_column(df, AMOUNT_COLUMN_CANDIDATES)
    if amount_col:
        print(f"✓ Transaction amount column: '{amount_col}'")
        print(f"  Range: {df[amount_col].min():,.2f} to {df[amount_col].max():,.2f}")
        print(f"  Mean: {df[amount_col].mean():,.2f} | Median: {df[amount_col].median():,.2f}")
        key_columns["amount"] = amount_col
    else:
        print("✗ No transaction amount column detected.")
    
    # Timestamp column
    time_col = find_column(df, TIMESTAMP_COLUMN_CANDIDATES)
    if time_col:
        print(f"✓ Time/Step column: '{time_col}'")
        print(f"  Range: {df[time_col].min()} to {df[time_col].max()}")
        key_columns["timestamp"] = time_col
    else:
        print("✗ No timestamp/step column detected.")
    
    # User identifier columns
    user_cols = [col for col in USER_ID_CANDIDATES if col in df.columns]
    if user_cols:
        print(f"✓ User identifier columns found: {user_cols}")
        for col in user_cols:
            print(f"  '{col}': {df[col].nunique():,} unique values")
        key_columns["user_ids"] = user_cols
    else:
        print("✗ No user identifier columns detected.")
    
    # Categorical columns
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        print(f"\nCategorical columns ({len(cat_cols)}):")
        for col in cat_cols:
            n_unique = df[col].nunique()
            print(f"  '{col}': {n_unique} unique values", end="")
            if n_unique <= 10:
                print(f" → {df[col].value_counts().to_dict()}")
            else:
                print()
        key_columns["categorical"] = cat_cols
    
    # Numerical columns
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        print(f"\nNumerical columns ({len(num_cols)}): {num_cols}")
        key_columns["numerical"] = num_cols
    
    return key_columns


def generate_statistical_summary(df):
    """
    Generate a comprehensive statistical summary of the dataset.
    
    Args:
        df: pandas DataFrame
        
    Returns:
        pd.DataFrame: Descriptive statistics.
    """
    print(f"\n{'=' * 70}")
    print("STATISTICAL SUMMARY (Numerical Columns)")
    print(f"{'=' * 70}")
    
    desc = df.describe().T
    desc["skewness"] = df.select_dtypes(include=[np.number]).skew()
    desc["kurtosis"] = df.select_dtypes(include=[np.number]).kurtosis()
    
    print(desc.to_string())
    return desc


def generate_dataset_report(df, fraud_col, key_columns, n_missing, n_duplicates):
    """
    Generate and save a comprehensive dataset inspection report.
    
    Args:
        df: pandas DataFrame
        fraud_col: name of fraud label column (or None)
        key_columns: dict of identified key columns
        n_missing: total missing values
        n_duplicates: number of duplicate rows
    """
    report_path = REPORTS_DIR / "phase1_dataset_inspection.txt"
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("PHASE 1: DATASET INSPECTION REPORT\n")
        f.write("UPI Fraud Detection Project\n")
        f.write("=" * 70 + "\n\n")
        
        f.write(f"Dataset Shape: {df.shape[0]:,} rows × {df.shape[1]} columns\n")
        f.write(f"Memory Usage: {df.memory_usage(deep=True).sum() / (1024**2):.2f} MB\n\n")
        
        f.write("COLUMNS:\n")
        for i, (col, dtype) in enumerate(zip(df.columns, df.dtypes), 1):
            f.write(f"  {i:>3}. {col:<30} {str(dtype):<15} "
                    f"Nulls: {df[col].isnull().sum():<8} "
                    f"Unique: {df[col].nunique()}\n")
        
        f.write(f"\nFraud Label Column: {fraud_col if fraud_col else 'NOT FOUND'}\n")
        
        if fraud_col and set(df[fraud_col].unique()).issubset({0, 1}):
            n_fraud = df[fraud_col].sum()
            n_genuine = len(df) - n_fraud
            f.write(f"  Genuine: {n_genuine:,}\n")
            f.write(f"  Fraudulent: {n_fraud:,}\n")
            f.write(f"  Imbalance Ratio: {n_genuine / max(n_fraud, 1):.1f}:1\n")
        
        f.write(f"\nMissing Values: {df.isnull().sum().sum():,}\n")
        f.write(f"Duplicate Records: {n_duplicates:,}\n")
        
        f.write(f"\nKey Columns Identified:\n")
        for role, cols in key_columns.items():
            f.write(f"  {role}: {cols}\n")
        
        f.write("\n\nNUMERICAL STATISTICS:\n")
        f.write(df.describe().T.to_string())
        
        f.write("\n\n" + "=" * 70 + "\n")
        f.write("END OF PHASE 1 REPORT\n")
        f.write("=" * 70 + "\n")
    
    print(f"\n{'=' * 70}")
    print(f"Report saved to: {report_path}")
    print(f"{'=' * 70}")
    
    return report_path


def run_phase1():
    """
    Execute the complete Phase 1: Dataset Inspection pipeline.
    
    Returns:
        dict: Inspection results containing df, fraud_col, key_columns, etc.
    """
    print("\n" + "#" * 70)
    print("#" + " " * 20 + "PHASE 1: DATASET INSPECTION" + " " * 21 + "#")
    print("#" * 70)
    
    # Step 1: Load dataset
    df = load_dataset()
    
    # Step 2: Show first few rows
    print(f"\n{'=' * 70}")
    print("FIRST 5 ROWS")
    print(f"{'=' * 70}")
    print(df.head().to_string())
    
    # Step 3: Inspect all columns
    col_inspection = inspect_columns(df)
    
    # Step 4: Check fraud label
    fraud_col, has_label = check_fraud_label(df)
    
    # Step 5: Check missing values
    missing = check_missing_values(df)
    
    # Step 6: Check duplicates
    n_duplicates = check_duplicates(df)
    
    # Step 7: Identify key columns
    key_columns = identify_key_columns(df)
    
    # Step 8: Statistical summary
    stats = generate_statistical_summary(df)
    
    # Step 9: Generate report
    report_path = generate_dataset_report(
        df, fraud_col, key_columns,
        missing.sum(), n_duplicates
    )
    
    # Summary
    print(f"\n{'#' * 70}")
    print(f"# PHASE 1 SUMMARY")
    print(f"{'#' * 70}")
    print(f"  Total records       : {df.shape[0]:,}")
    print(f"  Total features      : {df.shape[1]}")
    print(f"  Fraud label column  : {fraud_col if fraud_col else 'NOT FOUND'}")
    if fraud_col and set(df[fraud_col].unique()).issubset({0, 1}):
        print(f"  Fraudulent records  : {df[fraud_col].sum():,} ({df[fraud_col].mean()*100:.4f}%)")
        print(f"  Genuine records     : {(1 - df[fraud_col]).sum():,} ({(1-df[fraud_col]).mean()*100:.4f}%)")
    print(f"  Missing values      : {missing.sum():,}")
    print(f"  Duplicate records   : {n_duplicates:,}")
    print(f"  Report saved to     : {report_path}")
    print(f"{'#' * 70}")
    
    return {
        "df": df,
        "fraud_col": fraud_col,
        "has_label": has_label,
        "key_columns": key_columns,
        "missing_values": missing,
        "n_duplicates": n_duplicates,
        "col_inspection": col_inspection,
        "stats": stats,
    }


if __name__ == "__main__":
    results = run_phase1()
