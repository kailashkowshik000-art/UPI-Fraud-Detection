"""
transaction_generator.py — NHPP Temporal Arrival & Genuine Transaction Engine
==============================================================================
Generates genuine UPI transactions governed by a Non-Homogeneous Poisson Process (NHPP).
Incorporates diurnal circadian rhythms, weekly leisure patterns, monthly salary spikes,
geographical transit mechanics, and realistic peer/merchant recipient matching.

Mathematical Specifications:
  - Timeline: Exact 180 days = 4,320 hours (Jan 1, 2024 to Jun 28, 2024 inclusive).
  - Intensity: lambda(t) = lambda_bar * f_diurnal(h) * f_dow(d) * f_payday(m).
  - Spatial movement: Haversine distance and physical speed bounds.
  - Channels: QR_CODE (52%), APP_PAY (36%), INTENT (9%), COLLECT_MANDATE (3%).
  - Liquidity feasibility: Amount bounded by current balance and user spending parameters.
"""

from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import math
import numpy as np

from simulation.generators.user_generator import UserAgent
from simulation.generators.merchant_generator import MerchantAgent
from simulation.generators.device_generator import DeviceManager, DeviceProfile


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculates great-circle distance between two points in kilometers."""
    r = 6371.0  # Earth radius km
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = math.sin(delta_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return float(r * c)


class TransactionArrivalEngine:
    """Computes time-varying arrival rates and calendar attributes across the 180-day timeline."""

    def __init__(self, start_date_str: str = "2024-01-01 00:00:00", total_hours: int = 4320):
        self.start_dt = datetime.strptime(start_date_str, "%Y-%m-%d %H:%M:%S")
        self.total_hours = total_hours

    def get_calendar_info(self, timestamp_hours: float) -> Tuple[datetime, int, int, int, int, int]:
        """
        Returns (dt, step, hour_of_day, day_of_week, is_weekend, day_of_month).
        step is 1-based integer hour (1 to 4320).
        """
        dt = self.start_dt + timedelta(hours=timestamp_hours)
        step = int(math.floor(timestamp_hours)) + 1
        hour = dt.hour
        dow = dt.weekday()  # 0=Monday, 6=Sunday
        is_wknd = 1 if dow in [5, 6] else 0
        dom = dt.day
        return dt, step, hour, dow, is_wknd, dom

    def compute_intensity_multiplier(self, timestamp_hours: float) -> float:
        """Evaluates f_diurnal(h) * f_dow(d) * f_payday(m)."""
        dt, _, hour, dow, is_wknd, dom = self.get_calendar_info(timestamp_hours)

        # Diurnal modulation with dual Gaussian peaks (13:00 lunch, 20:00 dinner/shopping)
        w1 = 1.35 * math.exp(-((hour - 13) ** 2) / (2 * (2.2 ** 2)))
        w2 = 1.65 * math.exp(-((hour - 20) ** 2) / (2 * (2.5 ** 2)))
        c0 = 0.15  # Baseline nocturnal dormant intensity
        f_diurnal = c0 + w1 + w2

        # Day of week modulation
        if dow in [0, 1, 2, 3]:
            f_dow = 0.95
        elif dow == 4:
            f_dow = 1.05
        else:
            f_dow = 1.18  # Weekend retail surge

        # Payday modulation (1st to 3rd of month salary surge)
        f_payday = 1.25 if dom in [1, 2, 3] else 1.0

        return float(f_diurnal * f_dow * f_payday)


class GenuineTransactionGenerator:
    """Generates authentic legitimate UPI transactions conforming to empirical banking distributions."""

    def __init__(
        self,
        users: Dict[str, UserAgent],
        merchants: Dict[str, MerchantAgent],
        device_manager: DeviceManager,
        random_seed: int = 42,
    ):
        self.users = users
        self.merchants = merchants
        self.device_manager = device_manager
        self.rng = np.random.default_rng(random_seed + 303)
        self.user_ids = list(users.keys())
        self.merchant_ids = list(merchants.keys())

        # Precompute user selection probability based on Pareto activity weights
        weights = np.array([users[u].activity_weight for u in self.user_ids], dtype=np.float64)
        self.user_p = weights / weights.sum()

    def generate_single_genuine_txn(
        self,
        timestamp_hours: float,
        calendar_info: Tuple[datetime, int, int, int, int, int],
        user: Optional[UserAgent] = None,
    ) -> Dict:
        """Generates one realistic genuine transaction record."""
        dt, step, hour, dow, is_weekend, dom = calendar_info

        if user is None:
            user_id = self.rng.choice(self.user_ids, p=self.user_p)
            user = self.users[user_id]
        else:
            user_id = user.user_id

        # Update salary if due
        current_day = int(timestamp_hours // 24)
        last_salary_m = getattr(user, "_last_salary_month", -1)
        user._last_salary_month = user.apply_salary_credit_if_due(current_day, last_salary_m)

        # Determine transaction archetype: P2M (68%), P2P Transfer (27%), Collect Request (4%), Debit (1%)
        txn_archetype = self.rng.choice(["P2M", "P2P", "COLLECT", "DEBIT"], p=[0.68, 0.27, 0.04, 0.01])

        if txn_archetype == "P2M":
            txn_type = "PAYMENT"
            recv_id = self.rng.choice(self.merchant_ids)
            merchant = self.merchants[recv_id]
            recv_is_merchant = 1
            recv_bank = merchant.bank
            m_cat = merchant.category
            raw_amt = float(self.rng.lognormal(mean=merchant.mean_log_amount, sigma=merchant.sigma_log_amount))
            # Typical P2M channel: QR_CODE (70%), APP_PAY (20%), INTENT (10%)
            channel = str(self.rng.choice(["QR_CODE", "APP_PAY", "INTENT"], p=[0.70, 0.20, 0.10]))
            recv_age_days = merchant.registration_age_days_initial + current_day
            recv_distinct_24h = merchant.get_distinct_senders_last_24h(timestamp_hours) + 1
            recv_ratio_24h = merchant.get_inflow_to_outflow_ratio_24h(timestamp_hours)
        else:
            txn_type = "TRANSFER" if txn_archetype == "P2P" else ("COLLECT_REQUEST" if txn_archetype == "COLLECT" else "DEBIT")
            # Pick a peer recipient distinct from sender
            recv_id = self.rng.choice(self.user_ids)
            while recv_id == user_id:
                recv_id = self.rng.choice(self.user_ids)
            peer = self.users[recv_id]
            recv_is_merchant = 0
            recv_bank = peer.bank
            m_cat = "P2P_TRANSFER"
            raw_amt = float(self.rng.lognormal(mean=user.spending_mean_log, sigma=user.spending_sigma_log))
            channel = "COLLECT_MANDATE" if txn_archetype == "COLLECT" else ("APP_PAY" if txn_archetype == "P2P" else "INTENT")
            recv_age_days = peer.account_age_days_initial + current_day
            recv_distinct_24h = max(1, len(peer.known_receivers) % 6)
            recv_ratio_24h = float(self.rng.uniform(0.75, 1.25))

        # High-value genuine transaction injection (rent, electronics, travel, jewelry, tuition)
        available_balance = max(100.0, user.current_balance)
        if self.rng.random() < 0.08 and available_balance >= 8000.0:
            raw_amt = float(self.rng.uniform(6000.0, min(75000.0, available_balance * 0.90)))

        # Enforce realistic liquidity bounds (genuine payments do not exceed available balance)
        amount = round(float(np.clip(raw_amt, 10.0, min(100000.0, available_balance * 0.95))), 2)

        # Device handling
        if self.rng.random() < 0.95 and user.primary_device_id in self.device_manager.device_pool:
            device = self.device_manager.device_pool[user.primary_device_id]
            is_new_device = 0
        else:
            # Genuine new device upgrade or secondary tablet/laptop
            device = self.device_manager.create_device(preferred_os=None, carrier=user.carrier)
            is_new_device = 1
        device.register_user(user_id)

        # Geographic coordinates & realistic displacement
        dist_home = float(np.clip(self.rng.exponential(scale=3.5), 0.1, 45.0))  # Most txns within 10 km
        angle = self.rng.uniform(0, 2 * math.pi)
        txn_lat = user.home_lat + (dist_home / 111.0) * math.cos(angle)
        txn_lon = user.home_lon + (dist_home / (111.0 * math.cos(math.radians(user.home_lat)))) * math.sin(angle)

        # Distance and speed from last transaction
        if user.last_txn_time_hours > 0:
            dist_last = haversine_distance_km(user.last_txn_lat, user.last_txn_lon, txn_lat, txn_lon)
            delta_t = max(0.0167, timestamp_hours - user.last_txn_time_hours)
            speed = min(120.0, dist_last / delta_t)  # Genuine terrestrial speed
        else:
            dist_last = 0.0
            speed = 0.0

        is_unusual_loc = 1 if (dist_home > 80.0 and self.rng.random() < 0.08) else 0
        is_interbank = 1 if user.bank != recv_bank else 0
        is_first_interaction = 0 if recv_id in user.known_receivers else 1
        is_nocturnal = 1 if (hour >= 23 or hour < 5) else 0

        # Construct raw record
        record = {
            "timestamp": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp_hours": timestamp_hours,
            "step": step,
            "hour_of_day": hour,
            "day_of_week": dow,
            "is_weekend": is_weekend,
            "amount": amount,
            "sender_id": user_id,
            "receiver_id": recv_id,
            "transaction_type": txn_type,
            "channel": channel,
            "merchant_category": m_cat,
            "receiver_is_merchant": recv_is_merchant,
            "sender_account_age_days": user.account_age_days_initial + current_day,
            "sender_bank": user.bank,
            "receiver_bank": recv_bank,
            "is_interbank": is_interbank,
            "sender_balance_before": round(available_balance, 2),
            "device_id": device.device_id,
            "device_os": device.device_os,
            "is_device_rooted": device.is_device_rooted,
            "is_emulator": device.is_emulator,
            "device_app_version_outdated": device.device_app_version_outdated,
            "network_type": device.network_type,
            "is_vpn_or_proxy": device.is_vpn_or_proxy,
            "ip_reputation_score": device.ip_reputation_score,
            "sim_card_carrier": device.sim_card_carrier,
            "sender_state": user.home_state,
            "geo_distance_from_home_km": round(dist_home, 2),
            "geo_distance_from_last_txn_km": round(dist_last, 2),
            "speed_from_last_txn_kmh": round(speed, 2),
            "is_unusual_location": is_unusual_loc,
            "is_first_interaction_with_receiver": is_first_interaction,
            "receiver_age_days": recv_age_days,
            "receiver_distinct_senders_last_24h": recv_distinct_24h,
            "receiver_inflow_to_outflow_ratio_24h": round(recv_ratio_24h, 3),
            "is_nocturnal_transaction": is_nocturnal,
            "is_new_device_for_user": is_new_device,
            "device_distinct_users_count": device.distinct_users_count,
            "is_fraud": 0,
            "fraud_scenario": "NONE",
            "fraud_attribution_notes": "Legitimate genuine consumer transaction conforming to baseline profile.",
            "post_txn_status": "SETTLED_SUCCESS",
        }

        # Update dynamic state
        user.record_transaction(amount, timestamp_hours, txn_lat, txn_lon, device.device_id, recv_id)
        if recv_is_merchant:
            self.merchants[recv_id].record_incoming_payment(user_id, amount, timestamp_hours)

        return record
