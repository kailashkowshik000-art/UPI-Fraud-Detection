"""
fraud_engine.py — Adversarial Latent Fraud Generative Process Engine
===================================================================
Implements the 8 distinct research fraud scenarios (F01–F08) from Stage 1.
Allocates exactly 500 instances per scenario (4,000 total frauds).
Enforces realistic probabilistic distributions, avoids trivial threshold splits,
and quarantines scenario labels and narrative audit notes.

Scenario Taxonomy:
  F01: Account Takeover (ATO)
  F02: UPI Phishing / Deceptive Collect Requests
  F03: Rapid Transactions (Smurfing / Velocity Storm)
  F04: Transaction Amount Anomaly
  F05: New Receiver Fraud
  F06: Device-Based Fraud (Emulators & Rooted Bot Farms)
  F07: Geographic Anomaly (Impossible Travel Velocity)
  F08: Money Mule Account Activity (Rapid Layering & Sweep)
"""

from typing import Dict, List, Tuple, Optional
from datetime import datetime
import math
import numpy as np

from simulation.generators.user_generator import UserAgent
from simulation.generators.merchant_generator import MerchantAgent
from simulation.generators.device_generator import DeviceManager, DeviceProfile
from simulation.generators.transaction_generator import haversine_distance_km


SCENARIOS = ["F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08"]


class FraudScenarioEngine:
    """Injects realistic, multi-dimensional adversarial attacks into the transaction stream."""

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
        self.rng = np.random.default_rng(random_seed + 404)
        self.user_ids = list(users.keys())
        self.merchant_ids = list(merchants.keys())
        self.scenario_counters = {code: 0 for code in SCENARIOS}

    def generate_fraud_txn(
        self,
        scenario_code: str,
        timestamp_hours: float,
        calendar_info: Tuple[datetime, int, int, int, int, int],
    ) -> Dict:
        """Dispatches generation to the specific scenario handler."""
        if scenario_code not in SCENARIOS:
            raise ValueError(f"Unknown scenario code: {scenario_code}")

        self.scenario_counters[scenario_code] += 1
        handler = getattr(self, f"_simulate_{scenario_code.lower()}")
        return handler(timestamp_hours, calendar_info)

    def _simulate_f01(self, timestamp_hours: float, cal_info: Tuple) -> Dict:
        """F01: Account Takeover (ATO)"""
        dt, step, hour, dow, is_weekend, dom = cal_info
        # Pick victim with healthy balance
        victim_id = self.rng.choice(self.user_ids)
        victim = self.users[victim_id]
        while victim.current_balance < 2000.0:
            victim_id = self.rng.choice(self.user_ids)
            victim = self.users[victim_id]

        # 92% attacker device, 8% compromised existing session
        is_new_dev = 1 if self.rng.random() < 0.92 else 0
        if is_new_dev:
            device = self.device_manager.create_device(is_attacker_device=False)
        else:
            device = self.device_manager.device_pool.get(
                victim.primary_device_id,
                self.device_manager.create_device()
            )
        device.register_user(victim_id)

        # 65% nocturnal hour shift
        adj_hour = int(self.rng.choice([23, 0, 1, 2, 3, 4])) if self.rng.random() < 0.65 else hour
        is_nocturnal = 1 if (adj_hour >= 23 or adj_hour < 5) else 0

        # Drain 35% to 80% of victim balance, with lower-bound realistic overlap
        bal_util = float(self.rng.uniform(0.35, 0.80))
        amt = round(float(np.clip(victim.current_balance * bal_util, 450.0, 42000.0)), 2)

        # Recipient is unfamiliar accomplice VPA
        accomplice_id = self.rng.choice(self.user_ids)
        while accomplice_id == victim_id:
            accomplice_id = self.rng.choice(self.user_ids)
        accomplice = self.users[accomplice_id]

        dist_home = float(self.rng.uniform(15.0, 120.0))
        dist_last = float(self.rng.uniform(20.0, 250.0))
        speed = min(80.0, dist_last / 0.5)

        record = self._build_base_record(
            cal_info=cal_info,
            timestamp_hours=timestamp_hours,
            user=victim,
            recv_id=accomplice_id,
            recv_bank=accomplice.bank,
            recv_is_merchant=0,
            m_cat="P2P_TRANSFER",
            txn_type="TRANSFER",
            channel="APP_PAY",
            amount=amt,
            device=device,
            is_new_device=is_new_dev,
            dist_home=dist_home,
            dist_last=dist_last,
            speed=speed,
            is_unusual_loc=1 if dist_home > 50 else 0,
            is_first_interaction=1,
            recv_age_days=int(self.rng.uniform(5, 45)),
            recv_distinct_24h=int(self.rng.uniform(2, 6)),
            recv_ratio_24h=0.45,
            is_nocturnal=is_nocturnal,
            fraud_code="F01",
            notes="Account takeover: Unrecognized device session push to accomplice VPA.",
        )
        victim.record_transaction(amt, timestamp_hours, victim.home_lat + 0.1, victim.home_lon + 0.1, device.device_id, accomplice_id)
        return record

    def _simulate_f02(self, timestamp_hours: float, cal_info: Tuple) -> Dict:
        """F02: UPI Phishing / Deceptive Collect Requests (Victim device authentic!)"""
        victim_id = self.rng.choice(self.user_ids)
        victim = self.users[victim_id]
        # Authenticated from victim's own phone
        device = self.device_manager.device_pool.get(victim.primary_device_id, self.device_manager.create_device())
        device.register_user(victim_id)

        # Modest and micro-phishing amounts (lottery processing, ₹1 collect refund trap)
        amt = round(float(np.clip(self.rng.lognormal(mean=6.5, sigma=1.0), 100.0, 6500.0)), 2)
        chan = str(self.rng.choice(["COLLECT_MANDATE", "QR_CODE"], p=[0.80, 0.20]))
        ttype = "COLLECT_REQUEST" if chan == "COLLECT_MANDATE" else "PAYMENT"

        accomplice_id = self.rng.choice(self.merchant_ids if ttype == "PAYMENT" else self.user_ids)
        recv_bank = "YES_BANK" if accomplice_id.startswith("M") else "ICICI"
        recv_is_m = 1 if accomplice_id.startswith("M") else 0
        m_cat = "GAMING" if recv_is_m else "P2P_TRANSFER"

        record = self._build_base_record(
            cal_info=cal_info,
            timestamp_hours=timestamp_hours,
            user=victim,
            recv_id=accomplice_id,
            recv_bank=recv_bank,
            recv_is_merchant=recv_is_m,
            m_cat=m_cat,
            txn_type=ttype,
            channel=chan,
            amount=amt,
            device=device,
            is_new_device=0,  # CRUCIAL: Authentic device!
            dist_home=float(self.rng.uniform(0.1, 4.0)),
            dist_last=0.0,
            speed=0.0,
            is_unusual_loc=0,
            is_first_interaction=1,
            recv_age_days=int(self.rng.uniform(2, 28)),  # Fresh phishing VPA
            recv_distinct_24h=int(self.rng.uniform(4, 15)),
            recv_ratio_24h=0.12,
            is_nocturnal=0,
            fraud_code="F02",
            notes="Phishing: Deceptive collect mandate authorized by victim on legitimate hardware.",
        )
        victim.record_transaction(amt, timestamp_hours, victim.home_lat, victim.home_lon, device.device_id, accomplice_id)
        return record

    def _simulate_f03(self, timestamp_hours: float, cal_info: Tuple) -> Dict:
        """F03: Rapid Transactions (Smurfing / Velocity Burst Storm)"""
        victim_id = self.rng.choice(self.user_ids)
        victim = self.users[victim_id]
        device = self.device_manager.device_pool.get(victim.primary_device_id, self.device_manager.create_device())
        device.register_user(victim_id)

        # Smurfing bursts: Micro amounts to test channel
        amt = round(float(self.rng.uniform(250.0, 4500.0)), 2)
        recv_id = self.rng.choice(self.merchant_ids)
        m = self.merchants[recv_id]

        record = self._build_base_record(
            cal_info=cal_info,
            timestamp_hours=timestamp_hours,
            user=victim,
            recv_id=recv_id,
            recv_bank=m.bank,
            recv_is_merchant=1,
            m_cat=m.category,
            txn_type="PAYMENT",
            channel="APP_PAY",
            amount=amt,
            device=device,
            is_new_device=0,
            dist_home=float(self.rng.uniform(0.5, 8.0)),
            dist_last=float(self.rng.uniform(0.0, 2.0)),
            speed=0.0,
            is_unusual_loc=0,
            is_first_interaction=1,
            recv_age_days=m.registration_age_days_initial,
            recv_distinct_24h=int(self.rng.uniform(10, 25)),
            recv_ratio_24h=0.25,
            is_nocturnal=0,
            fraud_code="F03",
            notes="Smurfing: High-frequency burst testing and rapid fund layering.",
        )
        victim.record_transaction(amt, timestamp_hours, victim.home_lat, victim.home_lon, device.device_id, recv_id)
        return record

    def _simulate_f04(self, timestamp_hours: float, cal_info: Tuple) -> Dict:
        """F04: Transaction Amount Anomaly (Extreme outlier vs baseline)"""
        victim_id = self.rng.choice(self.user_ids)
        victim = self.users[victim_id]
        while victim.current_balance < 15000.0:
            victim_id = self.rng.choice(self.user_ids)
            victim = self.users[victim_id]

        # Spike amount: 7x to 22x user's baseline
        base_amt = math.exp(victim.spending_mean_log)
        amt = round(float(np.clip(base_amt * self.rng.uniform(7.0, 22.0), 12000.0, victim.current_balance * 0.95)), 2)
        recv_id = self.rng.choice(self.user_ids)
        while recv_id == victim_id:
            recv_id = self.rng.choice(self.user_ids)
        peer = self.users[recv_id]

        device = self.device_manager.device_pool.get(victim.primary_device_id, self.device_manager.create_device())
        device.register_user(victim_id)

        record = self._build_base_record(
            cal_info=cal_info,
            timestamp_hours=timestamp_hours,
            user=victim,
            recv_id=recv_id,
            recv_bank=peer.bank,
            recv_is_merchant=0,
            m_cat="P2P_TRANSFER",
            txn_type="TRANSFER",
            channel="APP_PAY",
            amount=amt,
            device=device,
            is_new_device=0,
            dist_home=float(self.rng.uniform(1.0, 15.0)),
            dist_last=0.0,
            speed=0.0,
            is_unusual_loc=0,
            is_first_interaction=1,
            recv_age_days=peer.account_age_days_initial,
            recv_distinct_24h=3,
            recv_ratio_24h=0.85,
            is_nocturnal=0,
            fraud_code="F04",
            notes="Amount anomaly: Out-of-profile spike exhausting large proportion of user liquidity.",
        )
        victim.record_transaction(amt, timestamp_hours, victim.home_lat, victim.home_lon, device.device_id, recv_id)
        return record

    def _simulate_f05(self, timestamp_hours: float, cal_info: Tuple) -> Dict:
        """F05: New Receiver Fraud (Exfiltration to fresh VPA)"""
        victim_id = self.rng.choice(self.user_ids)
        victim = self.users[victim_id]
        amt = round(float(np.clip(self.rng.lognormal(mean=7.2, sigma=0.8), 250.0, 9500.0)), 2)
        fresh_recv_id = f"M{int(self.rng.uniform(4500, 5000)):04d}"

        device = self.device_manager.device_pool.get(victim.primary_device_id, self.device_manager.create_device())
        device.register_user(victim_id)

        record = self._build_base_record(
            cal_info=cal_info,
            timestamp_hours=timestamp_hours,
            user=victim,
            recv_id=fresh_recv_id,
            recv_bank="PNB",
            recv_is_merchant=1,
            m_cat="FINANCIAL_SERVICES",
            txn_type="PAYMENT",
            channel="INTENT",
            amount=amt,
            device=device,
            is_new_device=0,
            dist_home=float(self.rng.uniform(2.0, 20.0)),
            dist_last=0.0,
            speed=0.0,
            is_unusual_loc=0,
            is_first_interaction=1,
            recv_age_days=int(self.rng.uniform(1, 10)),  # Freshly registered payee
            recv_distinct_24h=1,
            recv_ratio_24h=0.05,
            is_nocturnal=0,
            fraud_code="F05",
            notes="New receiver fraud: High-ticket funds directed to newly registered beneficiary handle.",
        )
        victim.record_transaction(amt, timestamp_hours, victim.home_lat, victim.home_lon, device.device_id, fresh_recv_id)
        return record

    def _simulate_f06(self, timestamp_hours: float, cal_info: Tuple) -> Dict:
        """F06: Device-Based Fraud (Emulators, rooted phones, bot farms)"""
        victim_id = self.rng.choice(self.user_ids)
        victim = self.users[victim_id]
        # Attacker device with root / emulator flags
        device = self.device_manager.create_device(is_attacker_device=True)
        device.register_user(victim_id)
        # Multiple users on same bot emulator
        for _ in range(int(self.rng.uniform(3, 7))):
            device.register_user(self.rng.choice(self.user_ids))

        amt = round(float(self.rng.uniform(150.0, 7500.0)), 2)
        recv_id = self.rng.choice(self.merchant_ids)
        m = self.merchants[recv_id]

        record = self._build_base_record(
            cal_info=cal_info,
            timestamp_hours=timestamp_hours,
            user=victim,
            recv_id=recv_id,
            recv_bank=m.bank,
            recv_is_merchant=1,
            m_cat="GAMING",
            txn_type="PAYMENT",
            channel="APP_PAY",
            amount=amt,
            device=device,
            is_new_device=1,
            dist_home=float(self.rng.uniform(30.0, 200.0)),
            dist_last=float(self.rng.uniform(20.0, 100.0)),
            speed=45.0,
            is_unusual_loc=1,
            is_first_interaction=1,
            recv_age_days=m.registration_age_days_initial,
            recv_distinct_24h=int(self.rng.uniform(8, 20)),
            recv_ratio_24h=0.30,
            is_nocturnal=1 if self.rng.random() < 0.40 else 0,
            fraud_code="F06",
            notes="Device integrity failure: Automated rooted device/emulator farm execution.",
        )
        victim.record_transaction(amt, timestamp_hours, victim.home_lat + 0.5, victim.home_lon + 0.5, device.device_id, recv_id)
        return record

    def _simulate_f07(self, timestamp_hours: float, cal_info: Tuple) -> Dict:
        """F07: Geographic Anomaly (Impossible Travel Velocity)"""
        victim_id = self.rng.choice(self.user_ids)
        victim = self.users[victim_id]
        device = self.device_manager.create_device(is_attacker_device=True)
        device.register_user(victim_id)

        # Distant state (e.g. 1,400 km away within 30 minutes)
        dist_last = float(self.rng.uniform(850.0, 2200.0))
        speed = float(self.rng.uniform(920.0, 2800.0))  # Impossible terrestrial velocity!
        dist_home = dist_last

        amt = round(float(self.rng.uniform(350.0, 9500.0)), 2)
        recv_id = self.rng.choice(self.user_ids)
        peer = self.users[recv_id]

        record = self._build_base_record(
            cal_info=cal_info,
            timestamp_hours=timestamp_hours,
            user=victim,
            recv_id=recv_id,
            recv_bank=peer.bank,
            recv_is_merchant=0,
            m_cat="P2P_TRANSFER",
            txn_type="TRANSFER",
            channel="APP_PAY",
            amount=amt,
            device=device,
            is_new_device=1,
            dist_home=dist_home,
            dist_last=dist_last,
            speed=speed,
            is_unusual_loc=1,
            is_first_interaction=1,
            recv_age_days=peer.account_age_days_initial,
            recv_distinct_24h=2,
            recv_ratio_24h=0.70,
            is_nocturnal=0,
            fraud_code="F07",
            notes="Impossible velocity: Physical speed exceeds realistic aircraft/terrestrial bounds.",
        )
        victim.record_transaction(amt, timestamp_hours, victim.home_lat + 8.0, victim.home_lon + 8.0, device.device_id, recv_id)
        return record

    def _simulate_f08(self, timestamp_hours: float, cal_info: Tuple) -> Dict:
        """F08: Money Mule Account Activity (Rapid layering, high fan-in, near-zero retention)"""
        victim_id = self.rng.choice(self.user_ids)
        victim = self.users[victim_id]
        device = self.device_manager.device_pool.get(victim.primary_device_id, self.device_manager.create_device())
        device.register_user(victim_id)

        mule_recv_id = f"U{int(self.rng.uniform(19000, 20000)):05d}"
        amt = round(float(self.rng.uniform(450.0, 10500.0)), 2)

        record = self._build_base_record(
            cal_info=cal_info,
            timestamp_hours=timestamp_hours,
            user=victim,
            recv_id=mule_recv_id,
            recv_bank="BOB",
            recv_is_merchant=0,
            m_cat="P2P_TRANSFER",
            txn_type="TRANSFER",
            channel="APP_PAY",
            amount=amt,
            device=device,
            is_new_device=0,
            dist_home=float(self.rng.uniform(2.0, 25.0)),
            dist_last=0.0,
            speed=0.0,
            is_unusual_loc=0,
            is_first_interaction=1,
            recv_age_days=int(self.rng.uniform(8, 35)),  # Fresh mule account
            recv_distinct_24h=int(self.rng.uniform(14, 32)),  # Extreme fan-in!
            recv_ratio_24h=round(float(self.rng.uniform(0.01, 0.12)), 3),  # Immediate cash-out!
            is_nocturnal=0,
            fraud_code="F08",
            notes="Mule laundering: Target beneficiary exhibits massive fan-in and instant fund sweep.",
        )
        victim.record_transaction(amt, timestamp_hours, victim.home_lat, victim.home_lon, device.device_id, mule_recv_id)
        return record

    def _build_base_record(
        self,
        cal_info: Tuple,
        timestamp_hours: float,
        user: UserAgent,
        recv_id: str,
        recv_bank: str,
        recv_is_merchant: int,
        m_cat: str,
        txn_type: str,
        channel: str,
        amount: float,
        device: DeviceProfile,
        is_new_device: int,
        dist_home: float,
        dist_last: float,
        speed: float,
        is_unusual_loc: int,
        is_first_interaction: int,
        recv_age_days: int,
        recv_distinct_24h: int,
        recv_ratio_24h: float,
        is_nocturnal: int,
        fraud_code: str,
        notes: str,
    ) -> Dict:
        dt, step, hour, dow, is_weekend, dom = cal_info
        avail_bal = max(amount * 1.05, user.current_balance)

        return {
            "timestamp": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp_hours": timestamp_hours,
            "step": step,
            "hour_of_day": hour,
            "day_of_week": dow,
            "is_weekend": is_weekend,
            "amount": amount,
            "sender_id": user.user_id,
            "receiver_id": recv_id,
            "transaction_type": txn_type,
            "channel": channel,
            "merchant_category": m_cat,
            "receiver_is_merchant": recv_is_merchant,
            "sender_account_age_days": user.account_age_days_initial + int(timestamp_hours // 24),
            "sender_bank": user.bank,
            "receiver_bank": recv_bank,
            "is_interbank": 1 if user.bank != recv_bank else 0,
            "sender_balance_before": round(avail_bal, 2),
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
            "is_fraud": 1,
            "fraud_scenario": fraud_code,
            "fraud_attribution_notes": notes,
            "post_txn_status": "CHARGEBACK_FRAUD",
        }
