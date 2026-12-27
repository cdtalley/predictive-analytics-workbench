"""Telco mapping must not derive features from the churn label."""

from __future__ import annotations

import numpy as np

from workbench.data.loaders import _load_telco_churn


def test_telco_recency_not_determined_by_churn_label():
    bundle = _load_telco_churn()
    if bundle is None:
        # Offline / blocked network: skip without failing CI integrity.
        return
    df = bundle.frame
    # Within each recency bucket, both classes should appear if recency is label-free.
    # Stronger check: correlation between recency and churn should not be near ±1.
    corr = np.corrcoef(df["recency_days"].astype(float), df["churned"].astype(float))[0, 1]
    assert abs(corr) < 0.95

    # Recency distribution overlap across classes (not a pure step function of label).
    churned = df.loc[df["churned"] == 1, "recency_days"]
    kept = df.loc[df["churned"] == 0, "recency_days"]
    overlap = len(set(churned.unique()) & set(kept.unique()))
    assert overlap >= 1
