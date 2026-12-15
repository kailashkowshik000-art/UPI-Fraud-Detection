"""
device_generator.py — Mobile Hardware & Network Telemetry Generator
===================================================================
Models mobile devices, hardware integrity signals, network carriers,
connection media, and IP reputation telemetry for the UPI simulation ecosystem.

Mathematical & Empirical Specifications:
  - OS share: Android 75%, iOS 24%, Web/Other 1%.
  - Rooted/Jailbroken baseline: ~0.8% in legitimate devices.
  - Emulator baseline: ~0.1% in legitimate devices.
  - Outdated app version: ~8.5% in legitimate devices.
  - Network interfaces: 4G (55%), 5G (32%), Wi-Fi (12%), 3G (1%).
  - VPN/Proxy usage: ~3.2% in legitimate consumer sessions.
  - IP Reputation: Beta(1.2, 14.0) with genuine median ~0.07 (bounded [0.0, 1.0]).
"""

from dataclasses import dataclass, field
from typing import Dict, Set
import numpy as np


DEVICE_OS_TYPES = ["ANDROID", "IOS", "WEB"]
DEVICE_OS_WEIGHTS = [0.75, 0.24, 0.01]

NETWORK_TYPES = ["4G", "5G", "WIFI", "3G"]
NETWORK_WEIGHTS = [0.55, 0.32, 0.12, 0.01]


@dataclass
class DeviceProfile:
    device_id: str
    device_os: str
    is_device_rooted: int
    is_emulator: int
    device_app_version_outdated: int
    sim_card_carrier: str
    network_type: str
    is_vpn_or_proxy: int
    ip_reputation_score: float

    # Multi-tenancy tracking (device_distinct_users_count)
    associated_users: Set[str] = field(default_factory=set)

    def register_user(self, user_id: str):
        self.associated_users.add(user_id)

    @property
    def distinct_users_count(self) -> int:
        return max(1, len(self.associated_users))


class DeviceManager:
    """Manages the creation, assignment, and adversary spoofing of mobile devices."""

    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed + 202)
        self.device_pool: Dict[str, DeviceProfile] = {}
        self.device_counter = 0

    def create_device(
        self,
        device_id: str = None,
        is_attacker_device: bool = False,
        preferred_os: str = None,
        carrier: str = "JIO",
    ) -> DeviceProfile:
        if device_id is None:
            self.device_counter += 1
            device_id = f"DEV{self.device_counter:06d}"

        if is_attacker_device:
            # Emulators, rooted phones, VPNs, high-risk IPs for fraud scenarios (F06)
            dev_os = preferred_os if preferred_os else "ANDROID"
            is_rooted = int(self.rng.choice([0, 1], p=[0.58, 0.42]))
            is_emu = int(self.rng.choice([0, 1], p=[0.52, 0.48]))
            outdated = int(self.rng.choice([0, 1], p=[0.60, 0.40]))
            net_type = str(self.rng.choice(["4G", "WIFI", "5G"]))
            is_vpn = int(self.rng.choice([0, 1], p=[0.48, 0.52]))
            ip_rep = float(np.clip(self.rng.beta(a=4.5, b=2.2), 0.25, 0.98))
        else:
            # Genuine mobile consumer device
            dev_os = preferred_os if preferred_os else str(self.rng.choice(DEVICE_OS_TYPES, p=DEVICE_OS_WEIGHTS))
            is_rooted = 1 if (dev_os == "ANDROID" and self.rng.random() < 0.008) else 0
            is_emu = 1 if (dev_os == "ANDROID" and self.rng.random() < 0.001) else 0
            outdated = 1 if self.rng.random() < 0.085 else 0
            net_type = str(self.rng.choice(NETWORK_TYPES, p=NETWORK_WEIGHTS))
            is_vpn = 1 if self.rng.random() < 0.032 else 0
            # Beta distribution heavily skewed towards low risk (<0.15)
            ip_rep = float(np.clip(self.rng.beta(a=1.2, b=14.0), 0.01, 0.85))

        dev = DeviceProfile(
            device_id=device_id,
            device_os=dev_os,
            is_device_rooted=is_rooted,
            is_emulator=is_emu,
            device_app_version_outdated=outdated,
            sim_card_carrier=carrier,
            network_type=net_type,
            is_vpn_or_proxy=is_vpn,
            ip_reputation_score=round(ip_rep, 4),
        )
        self.device_pool[device_id] = dev
        return dev
