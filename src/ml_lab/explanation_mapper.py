"""
ml_lab/explanation_mapper.py — Plain-English SHAP Explanation & Action Mapper
===============================================================================
Translates exact TreeSHAP attributions (computed in raw log-odds margin space)
paired with actual unscaled transaction telemetry into clear, everyday English
explanations and practical next-step actions.

Strict Rules:
  - Every warning sign or reassuring point MUST originate from an actual SHAP
    attribution and actual observed transaction value.
  - Never invent transaction details or fabricate signals absent from telemetry.
  - Keep main explanations free of technical ML jargon (no SHAP/log-odds/etc.).
  - Never describe an AI warning sign as confirmed fraud.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


# Preserved for API contract compatibility & Technical Model Explanation view
EVIDENCE_DISTINCTION = (
    "Model Attribution Notice: These warning signs are derived from statistical TreeSHAP "
    "contributions to the AI score and are not independent confirmation that fraud occurred. "
    "Further verification is required."
)

# Plain-English Important Note shown on customer/investigator explanation cards
PLAIN_IMPORTANT_NOTE = (
    "These are warning signs identified by our AI system. They do not confirm that fraud "
    "has occurred. Further verification is required."
)

# Maps encoded feature prefixes back to raw TransactionPayload field names
CATEGORICAL_RAW_FIELDS = (
    "transaction_type",
    "channel",
    "merchant_category",
    "sender_bank",
    "receiver_bank",
    "device_os",
    "network_type",
    "sim_card_carrier",
    "sender_state",
)

_CATEGORICAL_FIELD_LABELS = {
    "transaction_type": "Payment Type",
    "channel": "Payment Method",
    "merchant_category": "Merchant Category",
    "sender_bank": "Sender Bank",
    "receiver_bank": "Recipient Bank",
    "device_os": "Device System",
    "network_type": "Connection Type",
    "sim_card_carrier": "Mobile Carrier",
    "sender_state": "Sender Location",
}

_WINDOW_LABELS = {
    "10m": "10 minutes",
    "1h": "1 hour",
    "24h": "24 hours",
}

_CATEGORY_SUMMARY_PHRASES = {
    "AMOUNT_ANOMALY": "an unusual payment amount",
    "VELOCITY_BURST": "several payments within a short time",
    "BENEFICIARY_RISK": "unfamiliar or risky recipient activity",
    "DEVICE_RISK": "an unusual or modified device",
    "LOCATION_NETWORK": "an unfamiliar location or masked network",
    "TIMING": "unusual transaction timing",
    "ACCOUNT_CONTEXT": "unusual account details",
}


def resolve_raw_feature_value(
    encoded_feature_name: str,
    raw_payload: Dict[str, Any],
    fallback_scaled_val: Any,
) -> Tuple[str, Any]:
    """Resolve an encoded model feature back to its raw field name and unscaled value."""
    if encoded_feature_name in raw_payload and raw_payload[encoded_feature_name] is not None:
        return encoded_feature_name, raw_payload[encoded_feature_name]

    for cat in CATEGORICAL_RAW_FIELDS:
        prefix = f"{cat}_"
        if encoded_feature_name.startswith(prefix):
            raw_cat_val = raw_payload.get(cat)
            return cat, raw_cat_val if raw_cat_val is not None else encoded_feature_name[len(prefix):]

    return encoded_feature_name, fallback_scaled_val


def _classify_driver_category(base_field: str) -> str:
    if base_field in {
        "amount",
        "amount_to_historical_avg_ratio",
        "amount_to_historical_max_ratio",
        "balance_utilization_ratio",
        "sender_balance_before",
        "sender_historical_avg_amount",
        "sender_historical_std_amount",
        "sender_historical_max_amount",
    }:
        return "AMOUNT_ANOMALY"
    if base_field in {
        "txn_count_last_10m",
        "txn_amount_sum_last_10m",
        "txn_count_last_1h",
        "txn_amount_sum_last_1h",
        "txn_count_last_24h",
        "txn_amount_sum_last_24h",
    }:
        return "VELOCITY_BURST"
    if base_field in {
        "is_first_interaction_with_receiver",
        "receiver_age_days",
        "receiver_distinct_senders_last_24h",
        "receiver_inflow_to_outflow_ratio_24h",
        "receiver_is_merchant",
        "receiver_bank",
    }:
        return "BENEFICIARY_RISK"
    if base_field in {
        "is_new_device_for_user",
        "is_device_rooted",
        "is_emulator",
        "device_app_version_outdated",
        "device_distinct_users_count",
        "device_os",
    }:
        return "DEVICE_RISK"
    if base_field in {
        "is_vpn_or_proxy",
        "ip_reputation_score",
        "geo_distance_from_home_km",
        "geo_distance_from_last_txn_km",
        "speed_from_last_txn_kmh",
        "is_unusual_location",
        "network_type",
        "sender_state",
    }:
        return "LOCATION_NETWORK"
    if base_field in {"hour_of_day", "is_nocturnal_transaction", "is_weekend", "day_of_week", "step"}:
        return "TIMING"
    return "ACCOUNT_CONTEXT"


def _as_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return float(val) if isinstance(val, bool) else None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _as_int(val: Any) -> Optional[int]:
    num = _as_float(val)
    return int(round(num)) if num is not None else None


def _is_flag_set(val: Any) -> Optional[bool]:
    num = _as_float(val)
    return (int(num) == 1) if num is not None else None


def _format_inr(val: Any) -> str:
    num = _as_float(val)
    if num is None:
        return str(val) if val is not None else "an undisclosed amount"
    return f"₹{num:,.2f}"


def _humanize_code(val: Any) -> str:
    if val is None:
        return "Unknown"
    text = str(val).strip().replace("_", " ")
    if text.upper() in {"QR CODE", "UPI", "ATM", "VPN", "IOS", "P2P", "P2M"}:
        return text.upper()
    return text.title()


def _parse_encoded_field(encoded_feature_name: str) -> Tuple[str, Optional[str]]:
    for cat in CATEGORICAL_RAW_FIELDS:
        prefix = f"{cat}_"
        if encoded_feature_name.startswith(prefix):
            return cat, encoded_feature_name[len(prefix):]
    return encoded_feature_name, None


def _build_plain_title_and_reason(
    base_field: str,
    ohe_category_val: Optional[str],
    raw_value: Any,
    increases: bool,
) -> Tuple[str, str]:
    """Generate a concise plain-English card title and 1-2 sentence explanation."""
    if base_field == "amount":
        amt = _format_inr(raw_value)
        if increases:
            return (
                "Unusual Payment Amount",
                f"The payment amount ({amt}) is unusually high compared with the expected spending pattern.",
            )
        return (
            "Normal Payment Amount",
            f"The payment amount ({amt}) fits comfortably within expected everyday spending.",
        )

    if base_field == "amount_to_historical_avg_ratio":
        ratio = _as_float(raw_value)
        if ratio is not None:
            if increases and ratio >= 2.0:
                return (
                    "Much Higher Than Usual",
                    f"This payment is {ratio:.1f} times larger than this account's usual average.",
                )
            if increases:
                return (
                    "Above Average Amount",
                    f"This payment ({ratio:.1f}x the usual average) stands out from normal activity.",
                )
            return (
                "Consistent Payment Size",
                f"The amount ({ratio:.1f}x usual average) stays close to the customer's typical spending.",
            )

    if base_field == "amount_to_historical_max_ratio":
        ratio = _as_float(raw_value)
        if ratio is not None:
            if increases and ratio >= 1.0:
                return (
                    "Exceeds Past Highest Payment",
                    f"This transfer is {ratio:.1f} times the highest payment previously made on this account.",
                )
            if increases:
                return (
                    "High Relative Amount",
                    f"The payment size relative to past spending ({ratio:.2f}x prior max) added to the warning.",
                )
            return (
                "Within Past Spending Range",
                "The amount stays within the account's normal past spending limits.",
            )

    if base_field == "balance_utilization_ratio":
        ratio = _as_float(raw_value)
        if ratio is not None:
            pct = ratio * 100.0
            if increases and pct >= 70.0:
                return (
                    "Most of Balance Being Spent",
                    f"This payment uses {pct:.0f}% of the available account balance at once.",
                )
            if increases:
                return (
                    "Notable Share of Balance",
                    f"Using {pct:.0f}% of the available balance in one transfer looked unusual here.",
                )
            return (
                "Healthy Remaining Balance",
                f"Only {pct:.0f}% of the account balance is being used, leaving a normal reserve.",
            )

    if base_field == "sender_balance_before":
        bal = _format_inr(raw_value)
        if increases:
            return (
                "Unusual Balance Context",
                f"The starting account balance ({bal}) looked unusual when paired with this transfer.",
            )
        return (
            "Normal Account Balance",
            f"The starting account balance ({bal}) aligns with regular usage on this account.",
        )

    if base_field in {"txn_count_last_10m", "txn_count_last_1h", "txn_count_last_24h"}:
        cnt = _as_int(raw_value)
        win_key = base_field.replace("txn_count_last_", "")
        win = _WINDOW_LABELS.get(win_key, win_key)
        if cnt is not None:
            if increases and cnt >= 2:
                return (
                    "Rapid Repeated Transactions",
                    f"Several transactions ({cnt} payments) happened within the past {win}.",
                )
            if increases:
                return (
                    "Recent Activity Spike",
                    f"Making {cnt} payment(s) in the past {win} stood out from typical account timing.",
                )
            return (
                "Steady Payment Pace",
                f"Only {cnt} payment(s) happened in the past {win}, showing no sudden rush of activity.",
            )

    if base_field in {"txn_amount_sum_last_10m", "txn_amount_sum_last_1h", "txn_amount_sum_last_24h"}:
        win_key = base_field.replace("txn_amount_sum_last_", "")
        win = _WINDOW_LABELS.get(win_key, win_key)
        total = _format_inr(raw_value)
        if increases:
            return (
                "High Recent Total Outflow",
                f"A total of {total} was sent within the past {win}, which is higher than usual.",
            )
        return (
            "Normal Recent Spending Total",
            f"Total money sent over the past {win} ({total}) stays within normal bounds.",
        )

    if base_field == "is_first_interaction_with_receiver":
        flag = _is_flag_set(raw_value)
        if flag is True:
            if increases:
                return (
                    "First-Time Recipient",
                    "This account has never sent money to this recipient before.",
                )
            return (
                "New Recipient (Low Concern)",
                "This is a new recipient, though other payment details look completely normal.",
            )
        if flag is False:
            return (
                "Known Trusted Recipient",
                "The customer has safely sent money to this recipient in the past.",
            )

    if base_field == "receiver_age_days":
        days = _as_int(raw_value)
        if days is not None:
            if increases and days <= 30:
                return (
                    "Very New Recipient Account",
                    f"The recipient's UPI account is only {days} day(s) old, which carries higher risk.",
                )
            if increases:
                return (
                    "Recipient Account History",
                    f"The recipient's account age ({days} days) stood out when combined with other signals.",
                )
            return (
                "Established Recipient Account",
                f"The recipient has had an active UPI account for {days} days.",
            )

    if base_field == "receiver_distinct_senders_last_24h":
        cnt = _as_int(raw_value)
        if cnt is not None:
            if increases and cnt >= 5:
                return (
                    "High Traffic Receiver",
                    f"The receiver collected money from {cnt} different people in the past 24 hours, which looks potentially risky.",
                )
            if increases:
                return (
                    "Unusual Receiver Activity",
                    f"The receiver got payments from {cnt} different sender(s) in the past 24 hours.",
                )
            return (
                "Normal Receiver Traffic",
                f"The receiver has normal recent activity ({cnt} sender(s) in the past 24 hours).",
            )

    if base_field == "receiver_inflow_to_outflow_ratio_24h":
        ratio = _as_float(raw_value)
        if ratio is not None:
            if increases:
                return (
                    "Unusual Receiver Fund Flow",
                    f"The way money enters and leaves the recipient's account over 24 hours ({ratio:.2f} inflow-to-outflow) appears potentially risky.",
                )
            return (
                "Balanced Receiver Activity",
                "The recipient's incoming and outgoing payment balance looks steady and normal.",
            )

    if base_field == "is_new_device_for_user":
        flag = _is_flag_set(raw_value)
        if flag is True:
            if increases:
                return (
                    "Unusual Device Used",
                    "The payment was made using a phone or device not normally seen on this account.",
                )
            return (
                "New Device (Low Concern)",
                "A newer device was used, while the rest of the transfer matches normal habits.",
            )
        if flag is False:
            return (
                "Recognized Account Device",
                "The payment was sent from a trusted device already associated with this account.",
            )

    if base_field == "is_device_rooted":
        flag = _is_flag_set(raw_value)
        if flag is True and increases:
            return (
                "Modified Device Security",
                "The device appears to be rooted or jailbroken, bypassing standard phone security.",
            )
        if flag is False:
            return (
                "Standard Device Security",
                "The phone's built-in security settings appear intact and unmodified.",
            )

    if base_field == "is_emulator":
        flag = _is_flag_set(raw_value)
        if flag is True and increases:
            return (
                "Simulated Device Detected",
                "This payment came from software imitating a mobile phone instead of a real handset.",
            )
        if flag is False:
            return (
                "Real Physical Device",
                "The payment was initiated from an ordinary physical handset.",
            )

    if base_field == "device_app_version_outdated":
        flag = _is_flag_set(raw_value)
        if flag is True and increases:
            return (
                "Outdated Payment App",
                "The transaction was sent from an older, un-updated version of the payment app.",
            )
        if flag is False:
            return (
                "Current App Version",
                "The payment was sent using an up-to-date version of the payment app.",
            )

    if base_field == "device_distinct_users_count":
        cnt = _as_int(raw_value)
        if cnt is not None:
            if increases and cnt >= 2:
                return (
                    "Shared Device Across Accounts",
                    f"This same device has been used by {cnt} different UPI accounts recently.",
                )
            if increases:
                return (
                    "Device Account History",
                    f"This device is linked to {cnt} account(s), contributing slightly to the alert.",
                )
            return (
                "Personal Single-User Device",
                f"This device is linked to only {cnt} UPI account, matching personal use.",
            )

    if base_field == "is_vpn_or_proxy":
        flag = _is_flag_set(raw_value)
        if flag is True and increases:
            return (
                "Hidden Network Connection",
                "The payment used a VPN or proxy connection, which masks the real location.",
            )
        if flag is False:
            return (
                "Direct Internet Connection",
                "The payment used a normal, unmasked internet connection.",
            )

    if base_field == "ip_reputation_score":
        score = _as_float(raw_value)
        if score is not None:
            if increases and score >= 0.5:
                return (
                    "Risky Network Connection",
                    f"The internet address used for this payment carries a higher risk rating ({score:.2f} out of 1.00).",
                )
            if increases:
                return (
                    "Network Address Check",
                    f"The connection's network rating ({score:.2f}) added slightly to the caution check.",
                )
            return (
                "Clean Network Connection",
                f"The internet address shows a safe, normal rating ({score:.2f} out of 1.00).",
            )

    if base_field == "speed_from_last_txn_kmh":
        spd = _as_float(raw_value)
        if spd is not None:
            if increases and spd >= 150.0:
                return (
                    "Unlikely Location Jump",
                    f"The payment location shifted very quickly since the previous transfer (implied speed of {spd:.0f} km/h).",
                )
            if increases:
                return (
                    "Unusual Location Change",
                    f"Movement between transactions ({spd:.0f} km/h) looked unusual for this account.",
                )
            return (
                "Consistent Location Movement",
                f"Distance and time since the previous payment ({spd:.0f} km/h) fit normal travel.",
            )

    if base_field in {"geo_distance_from_home_km", "geo_distance_from_last_txn_km"}:
        dist = _as_float(raw_value)
        ref = "home area" if "home" in base_field else "last payment location"
        if dist is not None:
            if increases:
                return (
                    "Far From Usual Area",
                    f"This payment occurred about {dist:.0f} km away from the account's {ref}.",
                )
            return (
                "Familiar Location Range",
                f"This payment occurred within {dist:.0f} km of the account's {ref}.",
            )

    if base_field == "is_unusual_location":
        flag = _is_flag_set(raw_value)
        if flag is True and increases:
            return (
                "Unfamiliar Location",
                "The payment originated from an area where this account does not normally transact.",
            )
        if flag is False:
            return (
                "Usual Payment Location",
                "The payment came from a familiar geographic area for this customer.",
            )

    if base_field == "is_nocturnal_transaction":
        flag = _is_flag_set(raw_value)
        if flag is True and increases:
            return (
                "Late-Night Transaction",
                "The transfer happened late at night (between 11 PM and 5 AM), outside normal daytime activity.",
            )
        if flag is False:
            return (
                "Normal Time of Day",
                "The payment took place during regular daytime or evening hours.",
            )

    if base_field == "hour_of_day":
        hr = _as_int(raw_value)
        if hr is not None:
            if increases:
                return (
                    "Unusual Hour of Day",
                    f"Making a payment around {hr:02d}:00 stood out from typical account timing.",
                )
            return (
                "Normal Hour of Day",
                f"Paying around {hr:02d}:00 fits normal daily habits on this account.",
            )

    if base_field == "sender_account_age_days":
        days = _as_int(raw_value)
        if days is not None:
            if increases:
                return (
                    "Account Age Pattern",
                    f"This account has been open for {days} days, which factored into the alert alongside other checks.",
                )
            return (
                "Established Customer Account",
                f"This account has an established history of {days} days.",
            )

    if base_field == "sender_historical_txn_count":
        cnt = _as_int(raw_value)
        if cnt is not None:
            if increases:
                return (
                    "Limited Account History",
                    f"The account has {cnt} prior transaction(s) on record, leaving a shorter baseline.",
                )
            return (
                "Steady Account History",
                f"The account has a regular history of {cnt} prior transaction(s).",
            )

    if base_field == "receiver_is_merchant":
        flag = _is_flag_set(raw_value)
        if flag is True:
            return (
                "Merchant Payment",
                "This transfer went to a merchant account."
                if increases
                else "This transfer went to a recognized merchant category.",
            )
        if flag is False:
            return (
                "Person-to-Person Transfer",
                "This transfer was sent directly to another individual rather than a merchant.",
            )

    if base_field == "is_interbank":
        flag = _is_flag_set(raw_value)
        if flag is True:
            return (
                "Cross-Bank Transfer",
                "Money moved between two different banks, which required extra checking alongside other signals."
                if increases
                else "Standard transfer between two banks.",
            )
        if flag is False:
            return (
                "Same-Bank Transfer",
                "Both accounts belong to the same bank, matching lower-risk routing.",
            )

    if ohe_category_val is not None:
        field_label = _CATEGORICAL_FIELD_LABELS.get(base_field, _humanize_code(base_field))
        observed = _humanize_code(raw_value if raw_value is not None else ohe_category_val)
        is_present = raw_value is not None and str(raw_value) == ohe_category_val
        if is_present:
            if increases:
                return (
                    f"Unusual {field_label}",
                    f"Using {observed} as the {field_label.lower()} carried higher caution for this transaction.",
                )
            return (
                f"Expected {field_label}",
                f"Using {observed} as the {field_label.lower()} fits normal account behavior.",
            )
        if increases:
            return (
                f"{field_label} Check",
                f"The {field_label.lower()} ({observed}) differed from lower-risk patterns.",
            )
        return (
            f"Normal {field_label}",
            f"The {field_label.lower()} ({observed}) aligns with routine transactions.",
        )

    pretty_field = _humanize_code(base_field)
    val_text = _humanize_code(raw_value) if isinstance(raw_value, str) else str(raw_value)
    if increases:
        return (
            f"Unusual {pretty_field}",
            f"The observed {pretty_field.lower()} ({val_text}) stood out from expected account patterns.",
        )
    return (
        f"Normal {pretty_field}",
        f"The observed {pretty_field.lower()} ({val_text}) looks consistent with normal activity.",
    )


def format_human_reason(
    encoded_feature_name: str,
    raw_value: Any,
    shap_attribution: float,
) -> Dict[str, Any]:
    """Build one factual, plain-English reason item from actual SHAP + raw value."""
    base_field, ohe_category_val = _parse_encoded_field(encoded_feature_name)
    category = _classify_driver_category(base_field)
    increases = shap_attribution > 0

    title, text = _build_plain_title_and_reason(
        base_field=base_field,
        ohe_category_val=ohe_category_val,
        raw_value=raw_value,
        increases=increases,
    )

    return {
        "feature_name": encoded_feature_name,
        "raw_field": base_field,
        "raw_value": raw_value,
        "shap_attribution": round(float(shap_attribution), 6),
        "direction": "INCREASES_FRAUD_RISK" if increases else "DECREASES_FRAUD_RISK",
        "category": category,
        "title": title,
        "reason": text,
    }


def build_recommended_actions(
    risk_level: str,
    predicted_label: str,
    positive_reasons: List[Dict[str, Any]],
) -> List[str]:
    """Recommend 2-3 practical next steps in plain English aligned to observed findings."""
    categories = {r["category"] for r in positive_reasons}
    actions: List[str] = []

    if predicted_label == "FRAUD" or risk_level in ("CRITICAL", "HIGH"):
        actions.append("Hold or pause this payment until you confirm it was genuinely requested.")
        if "AMOUNT_ANOMALY" in categories or "VELOCITY_BURST" in categories:
            actions.append(
                "Contact the account holder on a trusted phone number to confirm the payment amount and recent transfers."
            )
        if "DEVICE_RISK" in categories:
            actions.append(
                "Ask the customer if they changed phones recently, and check for unauthorized device login or SIM-swap signs."
            )
        if "LOCATION_NETWORK" in categories:
            actions.append(
                "Verify the customer's recent location or travel and check whether they knowingly used a VPN."
            )
        if "BENEFICIARY_RISK" in categories:
            actions.append(
                "Confirm whether the customer knows this recipient personally and review the recipient's recent activity."
            )
        if len(actions) < 2:
            actions.append(
                "Verify the payment directly with the customer and check recent account messages before releasing funds."
            )
        if len(actions) < 3:
            actions.append(
                "Record the customer's confirmation or dispute decision in the investigation log before closing this alert."
            )
    elif risk_level == "MEDIUM":
        actions.append(
            "Monitor follow-up transfers from this account over the next 24 hours for any repeat warning signs."
        )
        if "BENEFICIARY_RISK" in categories or "AMOUNT_ANOMALY" in categories:
            actions.append(
                "Require an extra confirmation check (such as a one-time passcode) if another large or new transfer follows."
            )
        else:
            actions.append(
                "Contact the customer only if additional unusual payments appear shortly after this one."
            )
        actions.append(
            "Keep the account active while noting this caution check for routine review."
        )
    else:
        actions.append("No immediate action is needed — this payment matches normal everyday account behavior.")
        actions.append("Allow the transaction to proceed normally under standard account monitoring.")
        if positive_reasons:
            actions.append(
                "Follow up only if the account holder later reports this payment as unrecognized."
            )

    return actions[:3]


def _select_plain_reasons(items: List[Dict[str, Any]], raw_payload: Dict[str, Any], limit: int) -> List[Dict[str, Any]]:
    """
    Prefer active, non-repetitive findings grounded in observed raw values so plain cards
    avoid confusing negative dummy checks (e.g., 'not QR code') unless no other items exist.
    """
    active: List[Dict[str, Any]] = []
    inactive_ohe: List[Dict[str, Any]] = []

    for item in items:
        base_field, ohe_val = _parse_encoded_field(item["feature_name"])
        raw_val = raw_payload.get(base_field, item.get("raw_value"))
        if ohe_val is not None and raw_val is not None and str(raw_val) != ohe_val:
            inactive_ohe.append(item)
        else:
            active.append(item)

    ordered = active + inactive_ohe
    selected: List[Dict[str, Any]] = []
    seen_titles = set()
    for item in ordered:
        title = item.get("title") or item["feature_name"]
        if title in seen_titles:
            continue
        seen_titles.add(title)
        selected.append(item)
        if len(selected) >= limit:
            break
    return selected


def _build_intro_summary(
    predicted_label: str,
    risk_level: str,
    top_pos: List[Dict[str, Any]],
    top_neg: List[Dict[str, Any]],
) -> str:
    """Create a short, jargon-free introductory sentence answering why the payment was flagged or cleared."""
    if predicted_label == "FRAUD" or risk_level in ("HIGH", "CRITICAL"):
        themes: List[str] = []
        for item in top_pos:
            phrase = _CATEGORY_SUMMARY_PHRASES.get(item["category"])
            if phrase and phrase not in themes:
                themes.append(phrase)
            if len(themes) == 2:
                break
        if len(themes) == 2:
            return (
                f"Our system noticed unusual activity on this transaction, especially {themes[0]} "
                f"and {themes[1]}."
            )
        if len(themes) == 1:
            return f"Our system noticed unusual activity on this transaction, especially {themes[0]}."
        return "Our system noticed several unusual signs on this transaction that differ from normal account behavior."

    if risk_level == "MEDIUM":
        if top_pos:
            phrase = _CATEGORY_SUMMARY_PHRASES.get(top_pos[0]["category"], "a minor unusual detail")
            return (
                f"This payment looks mostly routine, though our system noticed {phrase} "
                "worth keeping an eye on."
            )
        return "This payment looks mostly routine, with minor activity differences worth monitoring."

    if top_neg:
        return (
            "This transaction matches expected account activity and did not show major warning signs."
        )
    return "This transaction fits within normal everyday spending patterns for this account."


def synthesize_narrative(
    feature_names: List[str],
    shap_vec: Any,
    raw_payload: Dict[str, Any],
    scaled_row: Dict[str, Any],
    calibrated_probability: float,
    risk_level: str,
    predicted_label: str,
    top_n: int = 5,
) -> Dict[str, Any]:
    """
    Generate plain-English positive/negative warning cards and practical next steps
    strictly grounded in actual TreeSHAP attributions and unscaled feature values.
    """
    pos_items: List[Dict[str, Any]] = []
    neg_items: List[Dict[str, Any]] = []

    for fname, s_val in zip(feature_names, shap_vec):
        s_float = round(float(s_val), 6)
        if abs(s_float) < 1e-6:
            continue
        _, raw_val = resolve_raw_feature_value(fname, raw_payload, scaled_row.get(fname))
        if raw_val is None:
            continue
        item = format_human_reason(fname, raw_val, s_float)
        if s_float > 0:
            pos_items.append(item)
        else:
            neg_items.append(item)

    pos_items.sort(key=lambda x: x["shap_attribution"], reverse=True)
    neg_items.sort(key=lambda x: x["shap_attribution"])

    top_pos = _select_plain_reasons(pos_items, raw_payload, limit=top_n)
    top_neg = _select_plain_reasons(neg_items, raw_payload, limit=top_n)
    actions = build_recommended_actions(risk_level, predicted_label, top_pos)
    summary = _build_intro_summary(predicted_label, risk_level, top_pos, top_neg)

    return {
        "human_summary": summary,
        "human_readable_reasons": top_pos,
        "mitigating_reasons": top_neg,
        "recommended_actions": actions,
        "evidence_distinction": EVIDENCE_DISTINCTION,
    }
