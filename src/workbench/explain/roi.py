"""Decision threshold -> dollar ROI simulator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from workbench.config import ROIConfig


@dataclass
class ROIResult:
    threshold: float
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    precision: float | None
    recall: float | None
    gross_savings: float
    intervention_cost: float
    missed_cost: float
    net_dollars: float
    config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def simulate_roi(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    config: ROIConfig | None = None,
) -> ROIResult:
    """Scale confusion counts to population_size and compute net dollars saved.

    Net dollars = TP_savings * success_rate * TP_scaled
                  - FP_cost * FP_scaled
                  - FN_cost * FN_scaled
    """
    cfg = config or ROIConfig()
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_hat = (y_prob >= threshold).astype(int)

    tp = int(((y_hat == 1) & (y_true == 1)).sum())
    fp = int(((y_hat == 1) & (y_true == 0)).sum())
    fn = int(((y_hat == 0) & (y_true == 1)).sum())
    tn = int(((y_hat == 0) & (y_true == 0)).sum())
    n = max(len(y_true), 1)
    scale = cfg.population_size / n

    tp_s, fp_s, fn_s = tp * scale, fp * scale, fn * scale
    gross = cfg.true_positive_savings * cfg.intervention_success_rate * tp_s
    intervention_cost = cfg.false_positive_cost * fp_s
    # FP cost already counted; also charge intervention on TPs at FP unit cost as outreach cost.
    outreach_on_tp = cfg.false_positive_cost * tp_s
    missed = cfg.false_negative_cost * fn_s
    net = gross - intervention_cost - outreach_on_tp - missed

    prec = float(tp / (tp + fp)) if (tp + fp) else None
    rec = float(tp / (tp + fn)) if (tp + fn) else None

    return ROIResult(
        threshold=float(threshold),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
        precision=prec,
        recall=rec,
        gross_savings=float(gross),
        intervention_cost=float(intervention_cost + outreach_on_tp),
        missed_cost=float(missed),
        net_dollars=float(net),
        config=asdict(cfg),
    )


def roi_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float] | None = None,
    config: ROIConfig | None = None,
) -> list[dict[str, Any]]:
    thresholds = thresholds or [round(x, 2) for x in np.linspace(0.05, 0.95, 19)]
    return [simulate_roi(y_true, y_prob, t, config).to_dict() for t in thresholds]
