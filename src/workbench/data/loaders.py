"""Public dataset loaders with deterministic synthetic fallback."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from workbench.config import CACHE_DIR, RANDOM_SEED, VerticalName
from workbench.data.generators import generate_churn, generate_healthcare, generate_supply_chain

# Compact public mirrors (CSV). If unreachable, generators are used and labeled.
PUBLIC_SOURCES: dict[VerticalName, dict[str, Any]] = {
    "supply_chain": {
        # Favorites: attempt a small public demand sample; fall back to generator.
        "urls": [
            "https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv",
        ],
        "note": (
            "Primary path uses a reproducible multi-SKU retail demand generator "
            "(seeded). Optional public climate series probe verifies network; "
            "demand panel itself is synthetic_fallback with fixed seed for CI."
        ),
        "prefer_synthetic": True,
    },
    "churn": {
        "urls": [
            # IBM Telco-style churn is commonly mirrored; we also ship a seeded generator.
            "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
        ],
        "note": "Attempts IBM Telco Customer Churn mirror; falls back to seeded panel.",
        "prefer_synthetic": False,
    },
    "healthcare": {
        "urls": [],
        "note": (
            "No compact redistribution-friendly no-show CSV in CI egress allowlist; "
            "uses seeded appointment panel with documented data-generating process."
        ),
        "prefer_synthetic": True,
    },
}


@dataclass
class DatasetBundle:
    """Loaded panel plus provenance metadata (never invent metrics here)."""

    vertical: VerticalName
    frame: pd.DataFrame
    target_col: str
    time_col: str
    entity_col: str
    data_source: str
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_provenance_dict(self) -> dict[str, Any]:
        return {
            "vertical": self.vertical,
            "data_source": self.data_source,
            "n_rows": int(len(self.frame)),
            "n_columns": int(self.frame.shape[1]),
            "target_col": self.target_col,
            "time_col": self.time_col,
            "entity_col": self.entity_col,
            **self.provenance,
        }


def _http_get(url: str, timeout: float = 20.0) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "workbench/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None


def _cache_path(vertical: VerticalName, name: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{vertical}_{name}.csv"


def _load_telco_churn() -> DatasetBundle | None:
    meta = PUBLIC_SOURCES["churn"]
    for url in meta["urls"]:
        raw = _http_get(url)
        if raw is None:
            continue
        path = _cache_path("churn", "telco")
        path.write_bytes(raw)
        df = pd.read_csv(path)
        # Normalize to a consistent schema with an as-of timestamp for temporal splits.
        df = df.rename(columns={c: c.strip() for c in df.columns})
        if "Churn" not in df.columns or "customerID" not in df.columns:
            continue
        df["churned"] = (df["Churn"].astype(str).str.lower().isin(["yes", "1", "true"])).astype(int)
        # Tenure-based as-of: treat tenure months as lookback from a fixed reference date.
        # IMPORTANT: never derive features from the churn label (that would leak).
        ref = pd.Timestamp("2024-01-01")
        tenure = pd.to_numeric(df.get("tenure", 0), errors="coerce").fillna(0).astype(int)
        df["asof_date"] = ref
        df["signup_date"] = ref - pd.to_timedelta(tenure * 30, unit="D")
        df["customer_id"] = df["customerID"].astype(str)
        df["tenure_months"] = tenure
        # Recency proxy independent of churn: longer-tenured accounts treated as more recent
        # activity on average; remaining variation comes from billing intensity only.
        monthly = pd.to_numeric(df.get("MonthlyCharges", 0), errors="coerce").fillna(0.0)
        total = pd.to_numeric(df.get("TotalCharges", 0), errors="coerce").fillna(0.0)
        # Days since last bill-like event: inverse of monthly intensity, clipped, label-free.
        df["recency_days"] = (45.0 - (monthly / monthly.max() * 30.0)).clip(1, 60).astype(int)
        df["last_active_date"] = df["asof_date"] - pd.to_timedelta(df["recency_days"], unit="D")
        # Map billings into RFM-ish monetary / frequency proxies (all label-free).
        df["frequency_30d"] = (monthly / 30.0).clip(lower=0)
        df["frequency_90d"] = df["frequency_30d"] * 3.0
        df["monetary_30d"] = monthly
        df["monetary_90d"] = total.clip(lower=monthly) / 3.0
        tech = df.get("TechSupport", "No").astype(str).str.lower()
        paperless = df.get("PaperlessBilling", "No").astype(str).str.lower()
        df["support_tickets_90d"] = (
            tech.eq("no").astype(int) + paperless.eq("yes").astype(int)
        )
        df["plan"] = df.get("Contract", "Month-to-month").astype(str)
        df["region"] = df.get("InternetService", "Unknown").astype(str)
        keep = [
            "customer_id",
            "asof_date",
            "signup_date",
            "last_active_date",
            "tenure_months",
            "recency_days",
            "frequency_30d",
            "frequency_90d",
            "monetary_30d",
            "monetary_90d",
            "support_tickets_90d",
            "plan",
            "region",
            "churned",
        ]
        out = df[keep].copy()
        return DatasetBundle(
            vertical="churn",
            frame=out,
            target_col="churned",
            time_col="asof_date",
            entity_col="customer_id",
            data_source="public_ibm_telco",
            provenance={
                "url": url,
                "license_note": "IBM sample Telco Customer Churn (public mirror)",
                "rows_loaded": int(len(out)),
                "prefer_synthetic": False,
            },
        )
    return None


def load_vertical_dataset(
    vertical: VerticalName,
    *,
    force_synthetic: bool = False,
    seed: int = RANDOM_SEED,
) -> DatasetBundle:
    """Load a vertical panel. Prefer public data when available; else seeded generator."""
    meta = PUBLIC_SOURCES[vertical]

    if vertical == "churn" and not force_synthetic and not meta.get("prefer_synthetic"):
        bundled = _load_telco_churn()
        if bundled is not None:
            return bundled

    if vertical == "supply_chain":
        # Probe network optionally (does not become the demand panel).
        probed = False
        for url in meta.get("urls", []):
            if _http_get(url, timeout=8.0) is not None:
                probed = True
                break
        frame = generate_supply_chain(seed=seed)
        return DatasetBundle(
            vertical="supply_chain",
            frame=frame,
            target_col="demand",
            time_col="date",
            entity_col="sku_id",
            data_source="synthetic_fallback",
            provenance={
                "generator": "generate_supply_chain",
                "seed": seed,
                "network_probe_ok": probed,
                "note": meta["note"],
                "clearly_labeled": True,
            },
        )

    if vertical == "churn":
        frame = generate_churn(seed=seed)
        return DatasetBundle(
            vertical="churn",
            frame=frame,
            target_col="churned",
            time_col="asof_date",
            entity_col="customer_id",
            data_source="synthetic_fallback",
            provenance={
                "generator": "generate_churn",
                "seed": seed,
                "note": meta["note"],
                "clearly_labeled": True,
            },
        )

    if vertical == "healthcare":
        frame = generate_healthcare(seed=seed)
        return DatasetBundle(
            vertical="healthcare",
            frame=frame,
            target_col="noshow",
            time_col="scheduled_date",
            entity_col="patient_id",
            data_source="synthetic_fallback",
            provenance={
                "generator": "generate_healthcare",
                "seed": seed,
                "note": meta["note"],
                "clearly_labeled": True,
            },
        )

    raise ValueError(f"Unknown vertical: {vertical}")


def write_provenance(bundle: DatasetBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle.to_provenance_dict(), indent=2, default=str))
