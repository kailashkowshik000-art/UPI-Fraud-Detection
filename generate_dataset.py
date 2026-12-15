"""
generate_dataset.py — Synthetic UPI Transaction Dataset Generator
==================================================================
Generates a realistic synthetic UPI fraud dataset for academic purposes.

This script creates a dataset that mimics real-world UPI transaction patterns:
- Highly imbalanced (fraud ≈ 1.3% of transactions)
- Realistic transaction types, amounts, and timing patterns
- User behaviour patterns (sender/receiver pairs)
- Multiple fraud patterns (large transfers, rapid sequences, etc.)

Usage:
    python generate_dataset.py

The generated dataset is saved to dataset/upi_transactions.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path
import random

# Reproducibility
np.random.seed(42)
random.seed(42)


def generate_upi_dataset(n_transactions=100000, fraud_rate=0.013):
    """
    Generate a synthetic UPI transaction dataset.
    
    Args:
        n_transactions: Total number of transactions to generate.
        fraud_rate: Approximate fraction of fraudulent transactions.
    
    Returns:
        pd.DataFrame: Synthetic UPI transaction dataset.
    """
    print(f"Generating {n_transactions:,} synthetic UPI transactions...")
    print(f"Target fraud rate: {fraud_rate*100:.1f}%")
    
    n_fraud = int(n_transactions * fraud_rate)
    n_genuine = n_transactions - n_fraud
    
    # =========================================================================
    # Transaction Types (mimicking UPI categories)
    # =========================================================================
    transaction_types = [
        "PAYMENT",        # Merchant payment
        "TRANSFER",       # P2P transfer
        "CASH_OUT",       # ATM / cash withdrawal
        "DEBIT",          # Direct debit
        "CASH_IN",        # Cash deposit
    ]
    
    # Type probabilities for genuine transactions
    genuine_type_probs = [0.40, 0.30, 0.15, 0.10, 0.05]
    # Type probabilities for fraudulent transactions (transfers and cash-outs more common)
    fraud_type_probs = [0.10, 0.35, 0.40, 0.10, 0.05]
    
    # =========================================================================
    # Generate User Accounts
    # =========================================================================
    n_senders = 5000
    n_receivers = 8000
    
    sender_ids = [f"U{str(i).zfill(6)}" for i in range(1, n_senders + 1)]
    receiver_ids = [f"M{str(i).zfill(6)}" for i in range(1, n_receivers + 1)]
    
    # =========================================================================
    # Generate Genuine Transactions
    # =========================================================================
    genuine_data = {
        "step": np.random.randint(1, 744, size=n_genuine),  # ~1 month in hours
        "type": np.random.choice(transaction_types, size=n_genuine, p=genuine_type_probs),
        "amount": [],
        "nameOrig": np.random.choice(sender_ids, size=n_genuine),
        "nameDest": np.random.choice(receiver_ids, size=n_genuine),
        "isFraud": np.zeros(n_genuine, dtype=int),
    }
    
    # Realistic amount distribution (log-normal, mostly small transactions)
    for i in range(n_genuine):
        txn_type = genuine_data["type"][i]
        if txn_type == "PAYMENT":
            amt = np.random.lognormal(mean=6.0, sigma=1.2)  # Median ~400
            amt = min(amt, 100000)
        elif txn_type == "TRANSFER":
            amt = np.random.lognormal(mean=7.0, sigma=1.5)  # Median ~1100
            amt = min(amt, 200000)
        elif txn_type == "CASH_OUT":
            amt = np.random.choice([500, 1000, 2000, 5000, 10000, 20000])
            amt += np.random.uniform(-50, 50)
        elif txn_type == "DEBIT":
            amt = np.random.lognormal(mean=6.5, sigma=1.0)
            amt = min(amt, 50000)
        else:  # CASH_IN
            amt = np.random.choice([1000, 2000, 5000, 10000, 25000, 50000])
            amt += np.random.uniform(-100, 100)
        genuine_data["amount"].append(round(max(amt, 1.0), 2))
    
    genuine_data["amount"] = np.array(genuine_data["amount"])
    
    # Generate balance columns
    genuine_data["oldbalanceOrg"] = np.random.lognormal(mean=9.0, sigma=1.5, size=n_genuine).round(2)
    genuine_data["newbalanceOrig"] = (genuine_data["oldbalanceOrg"] - genuine_data["amount"]).clip(0).round(2)
    genuine_data["oldbalanceDest"] = np.random.lognormal(mean=9.5, sigma=1.8, size=n_genuine).round(2)
    genuine_data["newbalanceDest"] = (genuine_data["oldbalanceDest"] + genuine_data["amount"]).round(2)
    
    # =========================================================================
    # Generate Fraudulent Transactions
    # =========================================================================
    fraud_data = {
        "step": np.random.randint(1, 744, size=n_fraud),
        "type": np.random.choice(transaction_types, size=n_fraud, p=fraud_type_probs),
        "amount": [],
        "nameOrig": np.random.choice(sender_ids[:500], size=n_fraud),  # Fraud from fewer accounts
        "nameDest": np.random.choice(receiver_ids[:200], size=n_fraud),  # To fewer destinations
        "isFraud": np.ones(n_fraud, dtype=int),
    }
    
    # Fraudulent amounts tend to be larger
    for i in range(n_fraud):
        txn_type = fraud_data["type"][i]
        pattern = np.random.choice(["large", "medium", "small_rapid"], p=[0.4, 0.35, 0.25])
        
        if pattern == "large":
            amt = np.random.uniform(50000, 500000)
        elif pattern == "medium":
            amt = np.random.uniform(10000, 100000)
        else:  # small_rapid — small but suspicious
            amt = np.random.uniform(1000, 15000)
        
        fraud_data["amount"].append(round(amt, 2))
    
    fraud_data["amount"] = np.array(fraud_data["amount"])
    
    # Fraudulent balance patterns (often drain the account)
    fraud_data["oldbalanceOrg"] = (fraud_data["amount"] * np.random.uniform(1.0, 1.5, size=n_fraud)).round(2)
    fraud_data["newbalanceOrig"] = np.zeros(n_fraud)  # Account drained
    fraud_data["oldbalanceDest"] = np.random.lognormal(mean=8.0, sigma=2.0, size=n_fraud).round(2)
    fraud_data["newbalanceDest"] = (fraud_data["oldbalanceDest"] + fraud_data["amount"]).round(2)
    
    # =========================================================================
    # Combine and Shuffle
    # =========================================================================
    genuine_df = pd.DataFrame(genuine_data)
    fraud_df = pd.DataFrame(fraud_data)
    
    df = pd.concat([genuine_df, fraud_df], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Sort by step (time ordering)
    df = df.sort_values("step").reset_index(drop=True)
    
    # Add transaction ID
    df.insert(0, "transaction_id", [f"TXN{str(i).zfill(8)}" for i in range(1, len(df) + 1)])
    
    # Introduce a small number of missing values (realistic)
    n_missing = int(n_transactions * 0.001)  # 0.1%
    missing_indices = np.random.choice(df.index, size=n_missing, replace=False)
    df.loc[missing_indices[:n_missing//2], "oldbalanceDest"] = np.nan
    df.loc[missing_indices[n_missing//2:], "newbalanceDest"] = np.nan
    
    # Reorder columns
    df = df[["transaction_id", "step", "type", "amount", "nameOrig",
             "oldbalanceOrg", "newbalanceOrig", "nameDest",
             "oldbalanceDest", "newbalanceDest", "isFraud"]]
    
    return df


def main():
    dataset_dir = Path(__file__).resolve().parent / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    output_path = dataset_dir / "upi_transactions.csv"
    
    df = generate_upi_dataset(n_transactions=100000)
    
    df.to_csv(output_path, index=False)
    
    print(f"\n{'=' * 60}")
    print(f"Dataset saved to: {output_path}")
    print(f"{'=' * 60}")
    print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"Fraud transactions: {df['isFraud'].sum():,} ({df['isFraud'].mean()*100:.2f}%)")
    print(f"Genuine transactions: {(1-df['isFraud']).sum():,} ({(1-df['isFraud']).mean()*100:.2f}%)")
    print(f"File size: {output_path.stat().st_size / (1024*1024):.2f} MB")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
