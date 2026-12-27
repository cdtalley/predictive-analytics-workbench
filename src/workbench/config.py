"""Shared configuration and constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
ARTIFACT_DIR = ROOT / "artifacts"
WEB_DATA_DIR = ROOT / "web" / "public" / "data"

VerticalName = Literal["supply_chain", "churn", "healthcare"]
VERTICALS: tuple[VerticalName, ...] = ("supply_chain", "churn", "healthcare")

RANDOM_SEED = 42


@dataclass(frozen=True)
class ROIConfig:
    """Dollar ROI simulator inputs (configurable costs and intervention success)."""

    false_positive_cost: float = 25.0
    false_negative_cost: float = 120.0
    true_positive_savings: float = 100.0
    intervention_success_rate: float = 0.35
    population_size: int = 10_000


@dataclass(frozen=True)
class TemporalSplitConfig:
    """Point-in-time temporal split configuration."""

    train_frac: float = 0.60
    valid_frac: float = 0.20
    # Remaining fraction is held out as test (strictly after valid).
    n_folds: int = 3
    min_train_rows: int = 200


@dataclass
class AblationStage:
    name: str
    description: str
    feature_groups: list[str] = field(default_factory=list)


ABLATION_STAGES: list[AblationStage] = [
    AblationStage(
        name="raw_baseline",
        description="Static / raw covariates only (no temporal or target leakage-prone features)",
        feature_groups=["raw"],
    ),
    AblationStage(
        name="plus_temporal",
        description="Raw + lag / rolling / EWMA / calendar / history aggregations",
        feature_groups=["raw", "temporal"],
    ),
    AblationStage(
        name="plus_interaction_oof",
        description="Temporal + interaction features + out-of-fold Bayesian target encodings",
        feature_groups=["raw", "temporal", "interaction", "oof_encoding"],
    ),
    AblationStage(
        name="plus_calibration",
        description="Full feature set with isotonic / Platt probability calibration",
        feature_groups=["raw", "temporal", "interaction", "oof_encoding", "calibrated"],
    ),
]
