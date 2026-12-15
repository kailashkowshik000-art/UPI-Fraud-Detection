"""
schemas/transaction.py — UPI Transaction Input Schemas
======================================================
Defines strict Pydantic V2 schemas for incoming UPI transactions.
Enforces type, range, categorical validation, and separation of audit metadata.
Directly maps to the 47 raw ML features established in Stage 4.
"""

from typing import Optional
from pydantic import BaseModel, Field


class TransactionPayload(BaseModel):
    """
    Schema for raw individual UPI transaction payload submitted to the API.
    Metadata fields are accepted strictly for client tracking and are NEVER fed into ML models.
    """
    # -------------------------------------------------------------
    # Tracking Metadata (Optional, strictly excluded from ML features)
    # -------------------------------------------------------------
    transaction_id: Optional[str] = Field(None, description="Optional transaction tracking identifier")
    timestamp: Optional[str] = Field(None, description="Optional transaction ISO-8601 timestamp")
    sender_id: Optional[str] = Field(None, description="Optional masked sender ID (e.g. SENDER_12345)")
    receiver_id: Optional[str] = Field(None, description="Optional masked receiver ID (e.g. REC_67890)")
    device_id: Optional[str] = Field(None, description="Optional client device ID")

    # -------------------------------------------------------------
    # 27 Numerical Features (25 Application + 2 Network Telemetry)
    # -------------------------------------------------------------
    step: int = Field(..., ge=0, description="Simulation hourly progression step")
    hour_of_day: int = Field(..., ge=0, le=23, description="Hour of day [0–23]")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week [0=Monday, 6=Sunday]")
    amount: float = Field(..., gt=0.0, le=1000000.0, description="Transaction amount in INR")
    sender_account_age_days: float = Field(..., ge=0.0, description="Sender account age in days")
    sender_balance_before: float = Field(..., ge=0.0, description="Sender balance prior to transaction in INR")
    ip_reputation_score: float = Field(..., ge=0.0, le=1.0, description="IP security reputation score [0=Proxy/Tor, 1=Clean]")
    geo_distance_from_home_km: float = Field(..., ge=0.0, description="Distance from user's primary residence in km")
    geo_distance_from_last_txn_km: float = Field(..., ge=0.0, description="Distance from immediate previous transaction in km")
    speed_from_last_txn_kmh: float = Field(..., ge=0.0, description="Implied physical transit speed between consecutive txns in km/h")
    sender_historical_txn_count: float = Field(..., ge=0.0, description="Total historical transactions by sender")
    sender_historical_avg_amount: float = Field(..., ge=0.0, description="Historical average amount sent by sender")
    sender_historical_std_amount: float = Field(..., ge=0.0, description="Historical amount standard deviation")
    sender_historical_max_amount: float = Field(..., ge=0.0, description="Historical maximum amount sent by sender")
    amount_to_historical_avg_ratio: float = Field(..., ge=0.0, description="Ratio of amount to historical average")
    amount_to_historical_max_ratio: float = Field(..., ge=0.0, description="Ratio of amount to historical maximum")
    balance_utilization_ratio: float = Field(..., ge=0.0, le=1.0, description="Ratio of amount to sender balance before transaction")
    txn_count_last_10m: float = Field(..., ge=0.0, description="Number of transactions by sender in last 10 minutes")
    txn_amount_sum_last_10m: float = Field(..., ge=0.0, description="Cumulative amount sent in last 10 minutes")
    txn_count_last_1h: float = Field(..., ge=0.0, description="Number of transactions by sender in last 1 hour")
    txn_amount_sum_last_1h: float = Field(..., ge=0.0, description="Cumulative amount sent in last 1 hour")
    txn_count_last_24h: float = Field(..., ge=0.0, description="Number of transactions by sender in last 24 hours")
    txn_amount_sum_last_24h: float = Field(..., ge=0.0, description="Cumulative amount sent in last 24 hours")
    receiver_age_days: float = Field(..., ge=0.0, description="Receiver account age in days")
    device_distinct_users_count: float = Field(..., ge=1.0, description="Distinct UPI accounts associated with device")

    # Central Clearing House Telemetry (Required for Combined model; optional for App model)
    receiver_distinct_senders_last_24h: Optional[float] = Field(
        None, ge=0.0,
        description="Distinct senders crediting receiver in last 24h. Required for Combined models."
    )
    receiver_inflow_to_outflow_ratio_24h: Optional[float] = Field(
        None, ge=0.0,
        description="24h receiver inflow-to-outflow ratio. Required for Combined models."
    )

    # -------------------------------------------------------------
    # 11 Binary Risk Markers [0 or 1]
    # -------------------------------------------------------------
    is_weekend: int = Field(..., ge=0, le=1, description="1 if transaction occurs on Saturday or Sunday, else 0")
    receiver_is_merchant: int = Field(..., ge=0, le=1, description="1 if receiver is a verified commercial merchant, else 0")
    is_interbank: int = Field(..., ge=0, le=1, description="1 if sender bank differs from receiver bank, else 0")
    is_device_rooted: int = Field(..., ge=0, le=1, description="1 if client device has root/jailbreak privileges, else 0")
    is_emulator: int = Field(..., ge=0, le=1, description="1 if transaction executes inside virtualized hardware, else 0")
    device_app_version_outdated: int = Field(..., ge=0, le=1, description="1 if UPI application version is outdated, else 0")
    is_vpn_or_proxy: int = Field(..., ge=0, le=1, description="1 if traffic originates from VPN, proxy, or anonymizer, else 0")
    is_unusual_location: int = Field(..., ge=0, le=1, description="1 if transaction origin is atypical for user, else 0")
    is_first_interaction_with_receiver: int = Field(..., ge=0, le=1, description="1 if sender has never transacted with receiver before, else 0")
    is_nocturnal_transaction: int = Field(..., ge=0, le=1, description="1 if transaction occurs between 23:00 and 05:00, else 0")
    is_new_device_for_user: int = Field(..., ge=0, le=1, description="1 if device is unrecognized for user, else 0")

    # -------------------------------------------------------------
    # 9 Categorical Features
    # -------------------------------------------------------------
    transaction_type: str = Field(..., description="COLLECT_REQUEST, DEBIT, PAYMENT, or TRANSFER")
    channel: str = Field(..., description="APP_PAY, COLLECT_MANDATE, INTENT, or QR_CODE")
    merchant_category: str = Field(..., description="DINING, EDUCATION, ENTERTAINMENT, FINANCIAL_SERVICES, GAMING, GROCERY, HEALTH, P2P_TRANSFER, SHOPPING, TRAVEL, UTILITIES")
    sender_bank: str = Field(..., description="AXIS, BOB, HDFC, ICICI, INDUSIND, KOTAK, PNB, or SBI")
    receiver_bank: str = Field(..., description="AXIS, BOB, HDFC, ICICI, INDUSIND, KOTAK, PNB, SBI, or YES_BANK")
    device_os: str = Field(..., description="ANDROID, IOS, or WEB")
    network_type: str = Field(..., description="3G, 4G, 5G, or WIFI")
    sim_card_carrier: str = Field(..., description="AIRTEL, BSNL, JIO, or VI")
    sender_state: str = Field(..., description="ANDHRA_PRADESH, DELHI, GUJARAT, KARNATAKA, MAHARASHTRA, RAJASTHAN, TAMIL_NADU, TELANGANA, UTTAR_PRADESH, or WEST_BENGAL")

    model_config = {
        "json_schema_extra": {
            "example": {
                "transaction_id": "TXN_DEMO_001",
                "timestamp": "2026-11-15T14:30:00Z",
                "sender_id": "SENDER_9921",
                "receiver_id": "REC_4401",
                "device_id": "DEV_8820",
                "step": 1500,
                "hour_of_day": 14,
                "day_of_week": 2,
                "amount": 2500.0,
                "sender_account_age_days": 420.0,
                "sender_balance_before": 15000.0,
                "ip_reputation_score": 0.05,
                "geo_distance_from_home_km": 3.2,
                "geo_distance_from_last_txn_km": 1.5,
                "speed_from_last_txn_kmh": 0.75,
                "sender_historical_txn_count": 85.0,
                "sender_historical_avg_amount": 2200.0,
                "sender_historical_std_amount": 750.0,
                "sender_historical_max_amount": 10000.0,
                "amount_to_historical_avg_ratio": 1.136,
                "amount_to_historical_max_ratio": 0.25,
                "balance_utilization_ratio": 0.1667,
                "txn_count_last_10m": 0.0,
                "txn_amount_sum_last_10m": 0.0,
                "txn_count_last_1h": 1.0,
                "txn_amount_sum_last_1h": 2500.0,
                "txn_count_last_24h": 4.0,
                "txn_amount_sum_last_24h": 6800.0,
                "receiver_age_days": 180.0,
                "device_distinct_users_count": 1.0,
                "receiver_distinct_senders_last_24h": 3.0,
                "receiver_inflow_to_outflow_ratio_24h": 0.85,
                "is_weekend": 0,
                "receiver_is_merchant": 1,
                "is_interbank": 1,
                "is_device_rooted": 0,
                "is_emulator": 0,
                "device_app_version_outdated": 0,
                "is_vpn_or_proxy": 0,
                "is_unusual_location": 0,
                "is_first_interaction_with_receiver": 0,
                "is_nocturnal_transaction": 0,
                "is_new_device_for_user": 0,
                "transaction_type": "PAYMENT",
                "channel": "QR_CODE",
                "merchant_category": "GROCERY",
                "sender_bank": "HDFC",
                "receiver_bank": "ICICI",
                "device_os": "ANDROID",
                "network_type": "4G",
                "sim_card_carrier": "AIRTEL",
                "sender_state": "MAHARASHTRA"
            }
        }
    }
