"""CLI Runner for Assortment-OT Launch Planning."""

import argparse
import os
import sys

import yaml

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.cost import CostWeights
from src.data import generate_city_shift_catalog, load_catalog_csv
from src.planner import AssortmentPlanner


def main() -> None:
    parser = argparse.ArgumentParser(description="Assortment-OT New-City Launch Planner")
    parser.add_argument("--config", type=str, default="configs/assortment.yaml", help="YAML config path")
    parser.add_argument("--catalog", type=str, default=None, help="Optional real catalog CSV path")
    parser.add_argument("--out", type=str, default=None, help="Optional path to save chosen assortment CSV")
    parser.add_argument("--seed", type=int, default=None, help="Override synthetic random seed")
    args = parser.parse_args()

    cfg = {}
    if args.config and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    seed = args.seed if args.seed is not None else cfg.get("seed", 7)
    s_cfg = cfg.get("sinkhorn", {})
    sh_cfg = cfg.get("shelf", {})
    cw_cfg = cfg.get("cost_weights", {})
    t_cfg = cfg.get("target", {})

    if args.catalog:
        catalog_df, segments, target_weights = load_catalog_csv(
            args.catalog, segment_weights=t_cfg.get("segment_weights")
        )
        mode_label = f"Catalog CSV ({args.catalog})"
    else:
        catalog_df, segments, target_weights = generate_city_shift_catalog(seed=seed)
        mode_label = f"Synthetic City Shift (seed={seed}, {len(catalog_df)} SKUs)"

    weights = CostWeights(
        embedding=float(cw_cfg.get("embedding", 1.00)),
        price=float(cw_cfg.get("price", 0.25)),
        perishable=float(cw_cfg.get("perishable", 0.20)),
        margin=float(cw_cfg.get("margin", 0.30)),
    )

    planner = AssortmentPlanner(
        reg=float(s_cfg.get("reg", 0.08)),
        tau=s_cfg.get("tau", 0.65),
        max_facings=int(sh_cfg.get("max_facings", 12)),
        max_perishable_lines=int(sh_cfg.get("max_perishable_lines", 8)),
        cost_weights=weights,
        max_iter=int(s_cfg.get("max_iter", 600)),
        tol=float(s_cfg.get("tol", 1e-9)),
    )

    result = planner.fit(catalog_df, segments, target_weights)

    print(f"\n=== Assortment-OT Launch Plan [{mode_label}] ===")
    print(f"Shelf cap: {planner.max_facings} facings | Cold-chain cap: {planner.max_perishable_lines} perishable lines")
    print("\n--- Policy Benchmark ---")
    for _, row in result.comparison_df.iterrows():
        cov_str = f"{row['demand_coverage'] * 100:.0f}%" if row["demand_coverage"] == row["demand_coverage"] else "N/A"
        mar_str = f"₹{row['margin_inr']:,.0f}" if row["margin_inr"] == row["margin_inr"] else "N/A"
        print(
            f"{row['policy']:<18} | Coverage: {cov_str:<5} | "
            f"Mix L1 Error: {row['category_mix_error']:<6.2f} | "
            f"Margin: {mar_str:<8} | Mix: {row['category_counts']}"
        )

    print("\n--- Selected Launch Shelf (Assortment-OT) ---")
    cols = ["sku_id", "sku_name", "category", "price", "margin", "perishable", "transported_mass"]
    print(result.assortment_df[cols].to_string(index=False))

    if args.out:
        out_dir = os.path.dirname(args.out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        result.assortment_df.to_csv(args.out, index=False)
        print(f"\n[OK] Saved launch assortment to {args.out}")


if __name__ == "__main__":
    main()
