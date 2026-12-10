"""Retail AI Mesh Bridge: Connects Assortment-OT to CLIP-Catalog, Fresh-Grade, and Deep-RL-Replenish."""

from typing import Mapping, Optional, Union

import numpy as np
import pandas as pd


def apply_clip_embeddings(
    catalog_df: pd.DataFrame,
    embeddings: Union[np.ndarray, Mapping[str, np.ndarray]],
) -> pd.DataFrame:
    """Replaces catalog `emb_*` columns with external CLIP-Catalog vectors.

    Args:
        catalog_df: Catalog DataFrame containing `sku_id`.
        embeddings: Either a 2D array of shape (len(catalog_df), d) or a mapping
            from `sku_id` to 1D embedding vector.

    Returns:
        Copy of catalog_df with updated `emb_0 .. emb_{d-1}` columns.
    """
    df = catalog_df.copy()

    if isinstance(embeddings, Mapping):
        if len(embeddings) == 0:
            raise ValueError("embeddings mapping cannot be empty")
        sample_vec = np.asarray(next(iter(embeddings.values())), dtype=np.float64)
        dim = sample_vec.shape[0]
        mat = np.zeros((len(df), dim), dtype=np.float64)
        existing_emb_cols = [c for c in df.columns if c.startswith("emb_")]
        for i, sku_id in enumerate(df["sku_id"]):
            if sku_id in embeddings:
                mat[i] = np.asarray(embeddings[sku_id], dtype=np.float64)
            elif len(existing_emb_cols) == dim:
                mat[i] = df.iloc[i][existing_emb_cols].to_numpy(dtype=np.float64)
            else:
                raise KeyError(f"Missing CLIP embedding for sku_id '{sku_id}'")
    else:
        mat = np.asarray(embeddings, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] != len(df):
            raise ValueError(
                f"Expected embeddings shape ({len(df)}, d), got {mat.shape}"
            )

    # Drop old emb_* columns and insert new CLIP columns cleanly
    keep_cols = [c for c in df.columns if not c.startswith("emb_")]
    df = df[keep_cols].copy()
    emb_df = pd.DataFrame(
        mat,
        columns=[f"emb_{j}" for j in range(mat.shape[1])],
        index=df.index,
    )
    return pd.concat([df, emb_df], axis=1)


def apply_fresh_grade_signals(
    catalog_df: pd.DataFrame,
    days_to_expire: Union[np.ndarray, list[float], Mapping[str, float]],
    cutoff_days: float = 3.0,
    base_perishable_weight: float = 0.20,
    ageing_multiplier: float = 1.5,
) -> tuple[pd.DataFrame, float]:
    """Marks SKUs with short Fresh-Grade shelf life as perishable and adapts cost weight.

    Any SKU whose estimated remaining shelf life is at or below `cutoff_days` gets
    `perishable = 1`. When the source wall is ageing (ageing share >= 25%), the
    effective perishable cost weight increases smoothly up to `base * ageing_multiplier`.
    """
    df = catalog_df.copy()

    if isinstance(days_to_expire, Mapping):
        days_arr = np.array(
            [float(days_to_expire.get(sid, 99.0)) for sid in df["sku_id"]],
            dtype=np.float64,
        )
    else:
        days_arr = np.asarray(days_to_expire, dtype=np.float64)
        if days_arr.shape != (len(df),):
            raise ValueError(
                f"days_to_expire length {days_arr.shape} must match catalog {len(df)}"
            )

    short_shelf_mask = days_arr <= float(cutoff_days)
    df["days_to_expire"] = np.round(days_arr, 2)
    df["perishable"] = np.where(short_shelf_mask, 1, df["perishable"].to_numpy(dtype=int))

    # Weight source ageing by source_demand if present, else uniform across SKUs
    src_weights = (
        df["source_demand"].to_numpy(dtype=np.float64)
        if "source_demand" in df.columns and df["source_demand"].sum() > 0
        else np.ones(len(df), dtype=np.float64)
    )
    ageing_share = float(np.sum(src_weights[short_shelf_mask]) / np.sum(src_weights))

    # Smoothly scale perishable weight when >=25% of source wall is near expiry
    if ageing_share <= 0.0:
        adj_weight = float(base_perishable_weight)
    else:
        ramp = min(1.0, ageing_share / 0.25)
        adj_weight = float(base_perishable_weight * (1.0 + (ageing_multiplier - 1.0) * ramp))

    return df, round(adj_weight, 4)


def compute_reorder_seed(
    transported_mass: np.ndarray,
    selected_mask: np.ndarray,
    case_pack: Union[int, np.ndarray] = 6,
    catalog_df: Optional[pd.DataFrame] = None,
) -> Union[np.ndarray, pd.DataFrame]:
    """Rounds transported weekly mass up to integer vendor case packs for Deep-RL-Replenish.

    Unselected SKUs always receive reorder_seed = 0.
    Selected SKUs with positive mass receive ceil(mass / case_pack) * case_pack.
    """
    mass_arr = np.asarray(transported_mass, dtype=np.float64)
    mask_arr = np.asarray(selected_mask, dtype=bool)
    cp_arr = np.broadcast_to(np.maximum(np.asarray(case_pack, dtype=int), 1), mass_arr.shape)

    seeds = np.zeros(len(mass_arr), dtype=int)
    active = mask_arr & (mass_arr > 0.0)
    seeds[active] = (np.ceil(mass_arr[active] / cp_arr[active]).astype(int)) * cp_arr[active]

    if catalog_df is None:
        return seeds

    out_df = catalog_df[["sku_id", "category", "price", "margin", "perishable"]].copy()
    if "sku_name" in catalog_df.columns:
        out_df.insert(1, "sku_name", catalog_df["sku_name"])
    out_df["selected"] = mask_arr
    out_df["transported_mass"] = np.round(mass_arr, 2)
    out_df["case_pack"] = cp_arr
    out_df["reorder_seed"] = seeds
    return out_df[out_df["selected"]].sort_values("reorder_seed", ascending=False).reset_index(drop=True)
