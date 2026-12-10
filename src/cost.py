"""Ground Cost Matrix Construction for Assortment Optimal Transport.

Combines four retail economics & catalog signals into C[i, j] (SKU i -> Segment j):
1. Embedding distance: Euclidean/cosine geometry in CLIP-Catalog or SKU feature space.
2. Price alignment: Normalized price distance relative to segment willingness-to-pay.
3. Perishable penalty: Cold-chain / spoilage cost on perishable SKUs.
4. Margin preference: Lower cost for higher unit-margin SKUs (bounded non-negative).
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class CostWeights:
    embedding: float = 1.00
    price: float = 0.25
    perishable: float = 0.20
    margin: float = 0.30


def compute_segment_prototypes(
    catalog_df: pd.DataFrame,
    emb_cols: list[str],
    segments: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Computes category-level prototype embeddings and mean target prices.

    In accordance with data/README.md, segment prototypes are the mean embedding
    of each category in first-seen order.
    """
    prototypes = []
    seg_prices = []
    for seg in segments:
        subset = catalog_df[catalog_df["category"] == seg]
        if len(subset) == 0:
            prototypes.append(np.zeros(len(emb_cols), dtype=np.float64))
            seg_prices.append(float(catalog_df["price"].mean()))
        else:
            prototypes.append(subset[emb_cols].to_numpy(dtype=np.float64).mean(axis=0))
            seg_prices.append(float(subset["price"].mean()))

    return np.vstack(prototypes), np.asarray(seg_prices, dtype=np.float64)


def build_cost_matrix(
    catalog_df: pd.DataFrame,
    segments: list[str],
    weights: Optional[CostWeights] = None,
    segment_prototypes: Optional[np.ndarray] = None,
    segment_prices: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Builds non-negative ground cost matrix C of shape (n_skus, n_segments).

    Lower C[i, j] indicates SKU i is a cheaper, higher-margin, safer match for segment j.
    """
    w = weights or CostWeights()
    emb_cols = [c for c in catalog_df.columns if c.startswith("emb_")]
    if not emb_cols:
        raise ValueError("Catalog must contain embedding columns prefixed with 'emb_'")

    sku_embs = catalog_df[emb_cols].to_numpy(dtype=np.float64)
    if segment_prototypes is None or segment_prices is None:
        auto_proto, auto_prices = compute_segment_prototypes(catalog_df, emb_cols, segments)
        if segment_prototypes is None:
            segment_prototypes = auto_proto
        if segment_prices is None:
            segment_prices = auto_prices

    # 1. Embedding distance: normalized squared L2 distance between SKU and segment prototype
    diff = sku_embs[:, None, :] - segment_prototypes[None, :, :]
    emb_dist = np.sum(diff ** 2, axis=-1)
    emb_scale = float(np.max(emb_dist)) if np.max(emb_dist) > 0 else 1.0
    emb_cost = emb_dist / emb_scale

    # 2. Price gap cost: |price_i - target_price_j| normalized by catalog price spread
    prices = catalog_df["price"].to_numpy(dtype=np.float64)[:, None]
    price_gap = np.abs(prices - segment_prices[None, :])
    price_scale = float(np.max(catalog_df["price"]) - np.min(catalog_df["price"]))
    price_scale = price_scale if price_scale > 0 else float(np.mean(prices)) or 1.0
    price_cost = price_gap / price_scale

    # 3. Perishable risk cost (0 for ambient grocery, 1 for perishable/cold-chain)
    perishable = catalog_df["perishable"].to_numpy(dtype=np.float64)[:, None]
    perishable_cost = np.broadcast_to(perishable, (len(catalog_df), len(segments)))

    # 4. Margin cost: 1 - normalized_margin in [0, 1] so highest-margin SKU has cost 0
    margins = catalog_df["margin"].to_numpy(dtype=np.float64)
    m_min, m_max = float(np.min(margins)), float(np.max(margins))
    if m_max > m_min:
        norm_margin = (margins - m_min) / (m_max - m_min)
    else:
        norm_margin = np.ones_like(margins)
    margin_cost = (1.0 - norm_margin)[:, None]
    margin_cost = np.broadcast_to(margin_cost, (len(catalog_df), len(segments)))

    total_cost = (
        w.embedding * emb_cost
        + w.price * price_cost
        + w.perishable * perishable_cost
        + w.margin * margin_cost
    )
    return np.maximum(total_cost, 0.0)
