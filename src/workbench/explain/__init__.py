"""SHAP explanations and decision-threshold ROI simulation."""

from workbench.explain.roi import ROIResult, simulate_roi
from workbench.explain.shap_explain import ShapBundle, compute_shap

__all__ = ["ROIResult", "simulate_roi", "ShapBundle", "compute_shap"]
