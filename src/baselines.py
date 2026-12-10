"""Heuristic Assortment Transfer Baselines: Copy-Top Sellers & Category-Quota."""

import numpy as np
import pandas as pd

from src.assortment import select_assortment_knapsack


def copy_top_assortment(
    catalog_df: pd.DataFrame,
    max_facings: int = 12,
    max_perishable_lines: int = 8,
) -> np.ndarray:
    """Selects SKUs strictly by source-city sales velocity subject to shelf caps."""
    source_dem = catalog_df["source_demand"].to_numpy(dtype=np.float64)
    facings = catalog_df["facings"].to_numpy(dtype=int)
    perishable = catalog_df["perishable"].to_numpy(dtype=int)
    return select_assortment_knapsack(
        mass=source_dem,
        facings=facings,
        perishable=perishable,
        max_facings=max_facings,
        max_perishable_lines=max_perishable_lines,
    )


def category_quota_assortment(
    catalog_df: pd.DataFrame,
    max_facings: int = 12,
    max_perishable_lines: int = 8,
) -> np.ndarray:
    """Allocates facings proportional to source-city category share, picking top source sellers."""
    n = len(catalog_df)
    selected = np.zeros(n, dtype=bool)
    facings = np.maximum(catalog_df["facings"].to_numpy(dtype=int), 1)
    perishable = catalog_df["perishable"].to_numpy(dtype=int)
    source_dem = catalog_df["source_demand"].to_numpy(dtype=np.float64)

    cat_totals = catalog_df.groupby("category", sort=False)["source_demand"].sum()
    total_src = float(cat_totals.sum())
    if total_src <= 0.0:
        return copy_top_assortment(catalog_df, max_facings, max_perishable_lines)

    raw_quotas = (cat_totals / total_src) * max_facings
    quotas = np.floor(raw_quotas).astype(int)
    remainder = int(max_facings - quotas.sum())
    if remainder > 0:
        fracs = (raw_quotas - quotas).to_numpy()
        top_cats = np.argsort(-fracs)[:remainder]
        for ci in top_cats:
            quotas.iloc[ci] += 1

    used_facings = 0
    used_perishable = 0

    for cat, quota_slots in quotas.items():
        if quota_slots <= 0:
            continue
        cat_indices = catalog_df.index[catalog_df["category"] == cat].to_numpy()
        cat_order = cat_indices[np.argsort(-source_dem[cat_indices], kind="mergesort")]
        cat_used = 0
        for idx in cat_order:
            f_need = int(facings[idx])
            is_perish = int(perishable[idx]) == 1
            if cat_used + f_need > quota_slots:
                continue
            if used_facings + f_need > max_facings:
                continue
            if is_perish and used_perishable + 1 > max_perishable_lines:
                continue
            selected[idx] = True
            cat_used += f_need
            used_facings += f_need
            if is_perish:
                used_perishable += 1

    # Fill any unspent slots due to cold-chain cap using ambient top source sellers
    if used_facings < max_facings:
        remaining_order = np.argsort(-source_dem, kind="mergesort")
        for idx in remaining_order:
            if selected[idx]:
                continue
            f_need = int(facings[idx])
            is_perish = int(perishable[idx]) == 1
            if used_facings + f_need > max_facings:
                continue
            if is_perish and used_perishable + 1 > max_perishable_lines:
                continue
            selected[idx] = True
            used_facings += f_need
            if is_perish:
                used_perishable += 1
            if used_facings >= max_facings:
                break

    return selected
