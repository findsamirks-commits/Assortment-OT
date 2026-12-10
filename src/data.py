"""Catalog Data Loader and Synthetic Gurgaon -> New City Shift Generator.

Generates a 40-SKU shared catalog across Dairy, Produce, and Grocery:
- Source city (Gurgaon): dairy-heavy weekly demand
- Destination city: produce-heavy weekly demand
"""

from typing import Optional

import numpy as np
import pandas as pd


DEFAULT_CATEGORIES = ["Dairy", "Produce", "Grocery"]

DAIRY_SKUS = [
    "Amul Taaza Milk 1L", "Mother Dairy Full Cream 1L", "Amul Paneer Fresh 200g",
    "Mother Dairy Dahi 400g", "Amul Salted Butter 100g", "Amul Cheese Slices 200g",
    "Epigamia Greek Yogurt 90g", "Amul Chaas Buttermilk 200ml", "Milky Mist Paneer 200g",
    "Amul Malai Cream 250ml", "Mother Dairy Lassi 200ml", "Britannia Cheese Cubes 200g",
    "Amul Mithai Mate 200g", "Danone Flavored Milk 180ml",
]

PRODUCE_SKUS = [
    "Fresh Hybrid Tomato 500g", "Fresh Banana Yelakki 500g", "Fresh Red Onion 1kg",
    "Fresh Potato Agra 1kg", "Fresh Shimla Apple 4pc", "Fresh Baby Spinach 250g",
    "Fresh Coriander Bunch 100g", "Fresh Lady Finger Bhindi 500g", "Fresh Green Peas 500g",
    "Fresh Cucumber English 500g", "Fresh Lemon Kagzi 250g", "Fresh Pomegranate 4pc",
    "Fresh Carrot Red 500g", "Fresh Capsicum Green 500g",
]

GROCERY_SKUS = [
    "Aashirvaad Chakki Atta 5kg", "Tata Sampann Toor Dal 1kg", "Fortune Sunflower Oil 1L",
    "Tata Salt Iodized 1kg", "India Gate Basmati Rice 1kg", "Maggi Masala Noodles 280g",
    "Britannia Good Day 200g", "Tata Tea Gold 250g", "Nescafe Classic 50g",
    "Surf Excel Matic 1kg", "Vim Dishwash Gel 500ml", "Kissan Tomato Ketchup 500g",
]


def generate_city_shift_catalog(
    seed: int = 7,
    produce_shift: float = 0.65,
    dairy_target_share: float = 0.10,
) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    """Builds the synthetic 40-SKU city-shift benchmark.

    Returns:
        catalog_df: 40-row DataFrame matching data/README.md contract.
        segments: First-seen category list ['Dairy', 'Produce', 'Grocery'].
        target_segment_weights: Normalized destination demand distribution over segments.
    """
    rng = np.random.default_rng(seed)

    produce_w = float(np.clip(produce_shift, 0.05, 0.90))
    dairy_w = float(np.clip(dairy_target_share, 0.05, 0.90 - produce_w))
    grocery_w = max(0.05, 1.0 - produce_w - dairy_w)
    target_segment_weights = np.array([dairy_w, produce_w, grocery_w], dtype=np.float64)
    target_segment_weights /= target_segment_weights.sum()

    # Category embedding centroids in 4D semantic space
    centroids = {
        "Dairy": np.array([1.8, -0.4, -0.5, 0.2]),
        "Produce": np.array([-0.6, 1.9, -0.3, 0.1]),
        "Grocery": np.array([-0.5, -0.6, 1.8, -0.2]),
    }

    rows = []
    sku_specs = (
        [("Dairy", name, 1) for name in DAIRY_SKUS]
        + [("Produce", name, 1) for name in PRODUCE_SKUS]
        + [("Grocery", name, 0) for name in GROCERY_SKUS]
    )

    # Track per-category rank to inject realistic concentration (power-law SKU curve)
    cat_counts = {"Dairy": 0, "Produce": 0, "Grocery": 0}
    for idx, (cat, name, perishable) in enumerate(sku_specs):
        rank = cat_counts[cat]
        cat_counts[cat] += 1

        emb = centroids[cat] + rng.normal(0.0, 0.22, size=4)

        if cat == "Dairy":
            price = float(np.round(rng.uniform(35, 140), 0))
            margin = float(np.round(price * rng.uniform(0.16, 0.22), 1))
            # Source city (Gurgaon) is dairy-heavy
            source_dem = float(np.round(145 * np.exp(-0.14 * rank) + rng.uniform(8, 22), 1))
            # Destination city buys much less dairy
            target_dem = float(np.round(28 * np.exp(-0.22 * rank) + rng.uniform(1, 5), 1))
        elif cat == "Produce":
            price = float(np.round(rng.uniform(25, 110), 0))
            margin = float(np.round(price * rng.uniform(0.24, 0.34), 1))
            # Source city has modest produce velocity
            source_dem = float(np.round(30 * np.exp(-0.18 * rank) + rng.uniform(2, 8), 1))
            # Destination city is heavily produce-driven (top 8 SKUs concentrated)
            scale = produce_w / 0.65
            target_dem = float(np.round(scale * (115 * np.exp(-0.12 * rank) + rng.uniform(5, 15)), 1))
        else:  # Grocery
            price = float(np.round(rng.uniform(45, 240), 0))
            margin = float(np.round(price * rng.uniform(0.18, 0.26), 1))
            source_dem = float(np.round(78 * np.exp(-0.15 * rank) + rng.uniform(5, 12), 1))
            scale = grocery_w / 0.25
            target_dem = float(np.round(scale * (88 * np.exp(-0.16 * rank) + rng.uniform(4, 10)), 1))

        # Adjust target demand slightly when slider moves toward dairy
        if cat == "Dairy":
            target_dem = float(np.round(target_dem * (dairy_w / 0.10), 1))

        rows.append({
            "sku_id": f"SKU-{idx + 1:03d}",
            "sku_name": name,
            "category": cat,
            "price": price,
            "margin": margin,
            "facings": 1,
            "perishable": perishable,
            "source_demand": source_dem,
            "target_demand": target_dem,
            "emb_0": float(emb[0]),
            "emb_1": float(emb[1]),
            "emb_2": float(emb[2]),
            "emb_3": float(emb[3]),
        })

    catalog_df = pd.DataFrame(rows)
    segments = list(dict.fromkeys(catalog_df["category"].tolist()))
    return catalog_df, segments, target_segment_weights


def load_catalog_csv(
    csv_path: str,
    segment_weights: Optional[list[float]] = None,
) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    """Loads a user-supplied catalog CSV matching the data/README.md schema."""
    df = pd.read_csv(csv_path)
    required = {"sku_id", "category", "price", "margin", "facings", "perishable", "source_demand"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Catalog CSV missing required columns: {sorted(missing)}")

    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    if len(emb_cols) < 2:
        raise ValueError("Catalog CSV must include at least two embedding columns (emb_0, emb_1, ...)")

    if "sku_name" not in df.columns:
        df["sku_name"] = df["sku_id"].astype(str)

    segments = list(dict.fromkeys(df["category"].tolist()))

    if segment_weights is not None:
        if len(segment_weights) != len(segments):
            raise ValueError(
                f"target.segment_weights has {len(segment_weights)} entries, "
                f"expected {len(segments)} matching categories {segments}"
            )
        w = np.asarray(segment_weights, dtype=np.float64)
        w = w / w.sum()
    else:
        # Uniform across segments if not provided
        w = np.ones(len(segments), dtype=np.float64) / len(segments)

    return df, segments, w
