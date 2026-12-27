"""Unit tests for vertical feature builders."""

from __future__ import annotations

import numpy as np

from workbench.data.generators import generate_churn, generate_healthcare, generate_supply_chain
from workbench.features import churn, healthcare, supply_chain


def test_supply_chain_feature_matrix_groups():
    df = supply_chain.build_supply_chain_features(generate_supply_chain(n_skus=2, n_days=40, seed=2))
    X, cols = supply_chain.feature_matrix(df, ["raw", "temporal", "interaction"])
    assert len(cols) > 5
    assert X.shape[1] == len(cols)
    assert np.isfinite(X.to_numpy()).all()


def test_churn_velocities_finite():
    df = churn.build_churn_features(generate_churn(n_customers=200, seed=3))
    assert np.isfinite(df["rfm_freq_velocity"]).all()
    assert np.isfinite(df["tenure_norm_hazard"]).all()
    X, cols = churn.feature_matrix(df, ["raw", "temporal", "interaction"])
    assert set(churn.TEMPORAL_FEATURES).issubset(cols)


def test_healthcare_splines_present():
    df = healthcare.build_healthcare_features(generate_healthcare(n_appointments=250, seed=4))
    assert "lead_time_tp_7" in df.columns
    assert "patient_hist_noshow_rate" in df.columns
    X, cols = healthcare.feature_matrix(df, ["raw", "temporal"])
    assert "clinic_congestion" in cols
