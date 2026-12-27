"""Reproducible synthetic dataset generators used only when public download fails.

Every row is generated from a fixed seed. Artifacts mark data_source as
synthetic_fallback with a clear provenance note.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from workbench.config import RANDOM_SEED


def generate_supply_chain(n_skus: int = 40, n_days: int = 365, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Multi-SKU daily demand with promo, lead-time, and seasonal structure."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    start = pd.Timestamp("2022-01-01")
    for sku in range(n_skus):
        base = rng.uniform(20, 120)
        season_amp = rng.uniform(5, 30)
        trend = rng.uniform(-0.01, 0.05)
        lead_time = int(rng.integers(1, 14))
        noise_scale = rng.uniform(3, 12)
        for d in range(n_days):
            date = start + pd.Timedelta(days=d)
            dow = date.day_of_week
            promo = int(rng.random() < 0.12)
            fourier = season_amp * np.sin(2 * np.pi * d / 365.25)
            weekend_bump = 8.0 if dow >= 5 else 0.0
            promo_lift = promo * rng.uniform(10, 35)
            demand = (
                base
                + trend * d
                + fourier
                + weekend_bump
                + promo_lift
                + rng.normal(0, noise_scale)
            )
            demand = max(0.0, float(demand))
            rows.append(
                {
                    "date": date,
                    "sku_id": f"SKU-{sku:03d}",
                    "store_id": f"STR-{sku % 8:02d}",
                    "demand": demand,
                    "promo": promo,
                    "lead_time_days": lead_time,
                    "unit_cost": float(rng.uniform(2, 25)),
                    "price": float(rng.uniform(5, 60)),
                    "category": f"CAT-{sku % 5}",
                }
            )
    return pd.DataFrame(rows)


def generate_churn(n_customers: int = 2500, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Customer churn panel with RFM-like usage and tenure signals."""
    rng = np.random.default_rng(seed)
    asof = pd.Timestamp("2024-06-01")
    rows: list[dict] = []
    for i in range(n_customers):
        tenure_months = int(rng.integers(1, 72))
        signup = asof - pd.DateOffset(months=tenure_months)
        recency_days = int(rng.integers(1, 90))
        frequency_30d = float(rng.poisson(lam=max(1, 12 - recency_days / 15)))
        frequency_90d = frequency_30d * rng.uniform(2.2, 3.8) + rng.normal(0, 1)
        monetary_30d = float(max(0, rng.normal(80, 40) * (1 + frequency_30d / 10)))
        monetary_90d = monetary_30d * rng.uniform(2.0, 3.5)
        tickets_90d = int(rng.poisson(lam=0.8 + (recency_days > 45) * 1.2))
        plan = rng.choice(["basic", "plus", "pro"], p=[0.45, 0.35, 0.20])
        # Latent hazard driven by recency, decay, support load, and short tenure.
        logit = (
            -1.8
            + 0.035 * recency_days
            - 0.08 * frequency_30d
            + 0.25 * tickets_90d
            - 0.015 * tenure_months
            + (0.4 if plan == "basic" else -0.2)
            + rng.normal(0, 0.35)
        )
        p_churn = 1 / (1 + np.exp(-logit))
        churned = int(rng.random() < p_churn)
        rows.append(
            {
                "customer_id": f"C-{i:05d}",
                "asof_date": asof,
                "signup_date": signup,
                "last_active_date": asof - pd.Timedelta(days=recency_days),
                "tenure_months": tenure_months,
                "recency_days": recency_days,
                "frequency_30d": frequency_30d,
                "frequency_90d": max(frequency_30d, frequency_90d),
                "monetary_30d": monetary_30d,
                "monetary_90d": max(monetary_30d, monetary_90d),
                "support_tickets_90d": tickets_90d,
                "plan": plan,
                "region": rng.choice(["NE", "SE", "MW", "W", "SW"]),
                "churned": churned,
            }
        )
    return pd.DataFrame(rows)


def generate_healthcare(n_appointments: int = 4000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Appointment no-show panel with lead-time and clinic congestion signals."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2023-01-01")
    clinics = [f"CLINIC-{i}" for i in range(6)]
    rows: list[dict] = []
    # Pre-draw a clinic-day utilization calendar for congestion features.
    util: dict[tuple[str, pd.Timestamp], float] = {}
    for clinic in clinics:
        for d in range(400):
            day = start + pd.Timedelta(days=d)
            util[(clinic, day.normalize())] = float(rng.uniform(0.35, 0.98))

    for i in range(n_appointments):
        sched_offset = int(rng.integers(30, 360))
        scheduled = (start + pd.Timedelta(days=sched_offset)).normalize()
        lead_time = int(rng.integers(0, 60))
        booked = scheduled - pd.Timedelta(days=lead_time)
        clinic = str(rng.choice(clinics))
        age = int(rng.integers(18, 90))
        prior_noshows = int(rng.poisson(lam=0.6))
        prior_kept = int(rng.poisson(lam=3.5))
        sms_reminder = int(rng.random() < 0.7)
        congestion = util[(clinic, scheduled)]
        dow = scheduled.day_of_week
        logit = (
            -2.2
            + 0.025 * lead_time
            + 0.45 * prior_noshows
            - 0.12 * prior_kept
            + 1.1 * congestion
            + (0.35 if dow == 0 else 0.0)
            - 0.4 * sms_reminder
            + (0.2 if age < 30 else 0.0)
            + rng.normal(0, 0.4)
        )
        p_noshow = 1 / (1 + np.exp(-logit))
        noshow = int(rng.random() < p_noshow)
        rows.append(
            {
                "appointment_id": f"A-{i:05d}",
                "patient_id": f"P-{rng.integers(0, 800):04d}",
                "clinic_id": clinic,
                "booked_date": booked,
                "scheduled_date": scheduled,
                "lead_time_days": lead_time,
                "age": age,
                "sex": rng.choice(["F", "M"]),
                "prior_noshows": prior_noshows,
                "prior_kept": prior_kept,
                "sms_reminder": sms_reminder,
                "clinic_day_utilization": congestion,
                "appointment_type": rng.choice(["new", "followup", "procedure"]),
                "noshow": noshow,
            }
        )
    return pd.DataFrame(rows)
