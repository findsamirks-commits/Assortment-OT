"""Evaluation Metrics for New-City Assortment Launch."""

from typing import Optional

import numpy as np
import pandas as pd


def demand_coverage(
    selected_mask: np.ndarray,
    target_demand: np.ndarray,
) -> float:
    """Fraction of held-out destination demand covered by selected SKUs."""
    total = float(np.sum(target_demand))
    if total <= 0.0:
        return 0.0
    return float(np.sum(target_demand[selected_mask]) / total)


def category_mix_l1_error(
    selected_mask: np.ndarray,
    catalog_df: pd.DataFrame,
    segments: list[str],
    target_demand: Optional[np.ndarray] = None,
    target_weights: Optional[np.ndarray] = None,
) -> float:
    """L1 distance between selected shelf's category share and destination category share."""
    facings = np.maximum(catalog_df["facings"].to_numpy(dtype=np.float64), 1.0)
    cats = catalog_df["category"].to_numpy()

    sel_facings = float(np.sum(facings[selected_mask]))
    shelf_share = np.zeros(len(segments), dtype=np.float64)
    if sel_facings > 0.0:
        for j, seg in enumerate(segments):
            shelf_share[j] = np.sum(facings[selected_mask & (cats == seg)]) / sel_facings

    if target_demand is not None and float(np.sum(target_demand)) > 0.0:
        total_td = float(np.sum(target_demand))
        target_share = np.array(
            [np.sum(target_demand[cats == seg]) / total_td for seg in segments],
            dtype=np.float64,
        )
    elif target_weights is not None:
        target_share = np.asarray(target_weights, dtype=np.float64)
        target_share = target_share / max(float(target_share.sum()), 1e-12)
    else:
        return 0.0

    return float(np.sum(np.abs(shelf_share - target_share)))


def margin_captured(
    selected_mask: np.ndarray,
    catalog_df: pd.DataFrame,
    target_demand: np.ndarray,
) -> float:
    """Total destination margin (INR) earned on selected SKUs."""
    margins = catalog_df["margin"].to_numpy(dtype=np.float64)
    return float(np.sum(target_demand[selected_mask] * margins[selected_mask]))


def evaluate_policy(
    policy_name: str,
    selected_mask: np.ndarray,
    catalog_df: pd.DataFrame,
    segments: list[str],
    target_weights: Optional[np.ndarray] = None,
) -> dict:
    """Computes full assortment scorecard for a given SKU selection mask."""
    has_target = "target_demand" in catalog_df.columns and catalog_df["target_demand"].notna().all()
    target_dem = (
        catalog_df["target_demand"].to_numpy(dtype=np.float64)
        if has_target
        else None
    )

    cats = catalog_df["category"].to_numpy()
    breakdown = {seg: int(np.sum(selected_mask & (cats == seg))) for seg in segments}

    cov = demand_coverage(selected_mask, target_dem) if target_dem is not None else np.nan
    l1_err = category_mix_l1_error(
        selected_mask, catalog_df, segments, target_demand=target_dem, target_weights=target_weights
    )
    margin = margin_captured(selected_mask, catalog_df, target_dem) if target_dem is not None else np.nan

    return {
        "policy": policy_name,
        "selected_skus": int(np.sum(selected_mask)),
        "perishable_lines": int(np.sum(catalog_df["perishable"].to_numpy()[selected_mask] == 1)),
        "demand_coverage": cov,
        "category_mix_error": round(l1_err, 4),
        "margin_inr": round(margin, 2) if not np.isnan(margin) else np.nan,
        "category_counts": breakdown,
    }
