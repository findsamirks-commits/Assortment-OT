"""Ten unit tests for Assortment-OT: Sinkhorn solver, cost geometry, knapsack, city shift, and mesh bridge."""

import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.assortment import select_assortment_knapsack
from src.cost import CostWeights, build_cost_matrix
from src.data import generate_city_shift_catalog
from src.eval import category_mix_l1_error, demand_coverage, margin_captured
from src.mesh_bridge import (
    apply_clip_embeddings,
    apply_fresh_grade_signals,
    compute_reorder_seed,
)
from src.planner import AssortmentPlanner
from src.sinkhorn import sinkhorn_balanced_log, sinkhorn_unbalanced_log


def test_01_balanced_sinkhorn_marginals():
    """Balanced log-domain Sinkhorn preserves exact row and column marginals."""
    a = np.array([10.0, 20.0, 30.0])
    b = np.array([15.0, 45.0])
    cost = np.array([[0.2, 0.9], [0.5, 0.3], [0.8, 0.1]])

    res = sinkhorn_balanced_log(a, b, cost, reg=0.05, max_iter=800, tol=1e-10)
    assert np.all(res.plan >= 0.0)
    assert np.allclose(res.plan.sum(axis=1), a, atol=1e-4)
    assert np.allclose(res.plan.sum(axis=0), b, atol=1e-4)
    assert res.marginal_error < 1e-6


def test_02_unbalanced_sinkhorn_converges_to_balanced_at_large_tau():
    """Unbalanced Sinkhorn matches balanced Sinkhorn as KL penalty tau -> large."""
    a = np.array([1.0, 1.0, 1.0, 1.0])
    b = np.array([2.5, 1.5])
    cost = np.array([[0.1, 0.9], [0.2, 0.8], [0.7, 0.3], [0.9, 0.1]])

    bal = sinkhorn_balanced_log(a, b, cost, reg=0.1, max_iter=600)
    unbal = sinkhorn_unbalanced_log(a, b, cost, reg=0.1, tau=500.0, max_iter=600)

    assert np.all(unbal.plan >= 0.0)
    assert np.allclose(unbal.plan / unbal.plan.sum(), bal.plan / bal.plan.sum(), atol=1e-2)


def test_03_uniform_supply_avoids_source_velocity_collapse():
    """Planner uses uniform SKU supply so destination mix drives allocation, not source velocity."""
    df, segs, target_w = generate_city_shift_catalog(seed=7)
    planner = AssortmentPlanner(reg=0.08, tau=0.65, max_facings=12, max_perishable_lines=8)
    out = planner.fit(df, segs, target_w)

    ot_dairy = int(out.comparison_df.set_index("policy").loc["Assortment-OT", "category_counts"]["Dairy"])
    cp_dairy = int(out.comparison_df.set_index("policy").loc["Copy top sellers", "category_counts"]["Dairy"])
    assert cp_dairy > ot_dairy


def test_04_cost_matrix_monotonicity_and_bounds():
    """Ground cost is non-negative and favors higher margin and lower perishability."""
    df, segs, _ = generate_city_shift_catalog(seed=7)
    cost = build_cost_matrix(df, segs, CostWeights(embedding=1.0, price=0.25, perishable=0.20, margin=0.30))

    assert cost.shape == (len(df), len(segs))
    assert np.all(cost >= 0.0)

    # Raising margin on SKU 0 must decrease its cost across all segments
    df_high_margin = df.copy()
    df_high_margin.loc[0, "margin"] = df["margin"].max() * 1.2
    cost_high = build_cost_matrix(df_high_margin, segs, CostWeights())
    assert np.all(cost_high[0] <= cost[0] + 1e-12)


def test_05_knapsack_enforces_facing_and_cold_chain_caps():
    """Knapsack respects both total facing budget and max perishable line cap."""
    mass = np.array([100, 90, 80, 70, 60, 50, 40, 30], dtype=float)
    facings = np.array([1, 2, 1, 1, 1, 1, 1, 1], dtype=int)
    perishable = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=int)

    sel = select_assortment_knapsack(mass, facings, perishable, max_facings=5, max_perishable_lines=2)
    assert int(np.sum(facings[sel])) <= 5
    assert int(np.sum(perishable[sel])) <= 2


def test_06_eval_metrics_correctness():
    """Coverage lies in [0, 1], L1 error lies in [0, 2], and margin sums selected items."""
    df, segs, target_w = generate_city_shift_catalog(seed=7)
    mask = np.zeros(len(df), dtype=bool)
    mask[:12] = True

    td = df["target_demand"].to_numpy()
    cov = demand_coverage(mask, td)
    l1 = category_mix_l1_error(mask, df, segs, target_demand=td, target_weights=target_w)
    mar = margin_captured(mask, df, td)

    assert 0.0 <= cov <= 1.0
    assert 0.0 <= l1 <= 2.0
    assert np.isclose(mar, np.sum(td[:12] * df["margin"].to_numpy()[:12]))


def test_07_synthetic_city_shift_ot_beats_baselines():
    """On seed 7 produce-heavy shift, Assortment-OT beats Copy-Top and Category-Quota."""
    df, segs, target_w = generate_city_shift_catalog(seed=7)
    planner = AssortmentPlanner(reg=0.08, tau=0.65, max_facings=12, max_perishable_lines=8)
    out = planner.fit(df, segs, target_w)
    comp = out.comparison_df.set_index("policy")

    ot = comp.loc["Assortment-OT"]
    cp = comp.loc["Copy top sellers"]
    qt = comp.loc["Category quota"]

    assert ot["category_counts"]["Produce"] == 8
    assert ot["category_counts"]["Grocery"] == 4
    assert ot["demand_coverage"] > cp["demand_coverage"]
    assert ot["demand_coverage"] > qt["demand_coverage"]
    assert ot["category_mix_error"] < cp["category_mix_error"]
    assert ot["margin_inr"] > cp["margin_inr"]


def test_08_mesh_bridge_clip_embeddings_override():
    """CLIP-Catalog embeddings cleanly replace emb_* columns and drive cost computation."""
    df, segs, _ = generate_city_shift_catalog(seed=7)
    clip_vecs = {sid: np.ones(8) * (idx + 1) for idx, sid in enumerate(df["sku_id"])}

    updated = apply_clip_embeddings(df, clip_vecs)
    emb_cols = [c for c in updated.columns if c.startswith("emb_")]
    assert len(emb_cols) == 8

    cost = build_cost_matrix(updated, segs, CostWeights())
    assert cost.shape == (len(df), len(segs))


def test_09_mesh_bridge_fresh_grade_perishable_and_ageing_weight():
    """Fresh-Grade short shelf-life flips ambient/other SKUs to perishable and boosts weight."""
    df, _, _ = generate_city_shift_catalog(seed=7)
    days = np.full(len(df), 10.0)
    # Mark half the catalog as near-expiry <= 3.0 days (including grocery SKUs)
    days[:20] = 2.0
    days[-2:] = 1.5

    updated, adj_weight = apply_fresh_grade_signals(
        df, days_to_expire=days, cutoff_days=3.0, base_perishable_weight=0.20, ageing_multiplier=1.5
    )

    assert int(updated.iloc[-1]["perishable"]) == 1
    assert int(updated.iloc[-2]["perishable"]) == 1
    assert adj_weight == pytest.approx(0.30, rel=1e-3)


def test_10_mesh_bridge_deep_rl_reorder_seed_case_pack_rounding():
    """compute_reorder_seed rounds transported mass UP to case-pack multiples for selected SKUs."""
    mass = np.array([13.2, 6.0, 25.0, 10.0])
    selected = np.array([True, True, False, True])

    seeds = compute_reorder_seed(mass, selected, case_pack=6)
    assert seeds.tolist() == [18, 6, 0, 12]
