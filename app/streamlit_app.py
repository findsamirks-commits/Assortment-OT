"""Streamlit Interactive Demo for Assortment-OT.

Visualizes the Optimal Transport plan (category x destination segment heatmap),
lets merchandisers tune destination mix, facing budget, and cold-chain cap,
and contrasts Assortment-OT against Copy-Top and Category-Quota baselines.
"""

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.cost import CostWeights
from src.data import generate_city_shift_catalog
from src.mesh_bridge import apply_fresh_grade_signals, compute_reorder_seed
from src.planner import AssortmentPlanner

st.set_page_config(
    page_title="Assortment-OT | City-to-City Dark Store Launch",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #0F172A;
        margin-bottom: 0.1rem;
    }
    .sub-title {
        font-size: 1.02rem;
        color: #475569;
        margin-bottom: 1.1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">🚚 Assortment-OT: Entropic Optimal Transport Launch Planner</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">'
    "Move a source city's demand onto a new city's customer segments via stabilized <b>Sinkhorn OT</b>, "
    "then cut the transport plan to launch <b>facing</b> and <b>cold-chain</b> caps."
    "</div>",
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Sidebar Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("🎯 Destination City Mix")
    produce_share = st.slider(
        "Produce Segment Share",
        min_value=0.10,
        max_value=0.80,
        value=0.65,
        step=0.05,
        help="Shift destination city toward Produce vs Dairy",
    )
    max_dairy = round(0.90 - produce_share, 2)
    dairy_share = st.slider(
        "Dairy Segment Share",
        min_value=0.05,
        max_value=max(0.05, max_dairy),
        value=min(0.10, max(0.05, max_dairy)),
        step=0.05,
    )
    grocery_share = round(max(0.05, 1.0 - produce_share - dairy_share), 2)
    st.caption(f"Target Mix -> Dairy: {dairy_share:.0%} | Produce: {produce_share:.0%} | Grocery: {grocery_share:.0%}")

    st.markdown("---")
    st.header("🧊 Shelf & Cold-Chain Caps")
    max_facings = st.slider("Max Launch Facings", min_value=6, max_value=24, value=12, step=1)
    max_perishable = st.slider("Cold-Chain Perishable Cap", min_value=0, max_value=14, value=8, step=1)

    st.markdown("---")
    st.header("⚖️ Sinkhorn OT & Mesh")
    reg = st.slider("Entropic Regularization (reg)", min_value=0.02, max_value=0.30, value=0.08, step=0.02)
    tau = st.slider("KL Marginal Weight (tau)", min_value=0.20, max_value=2.00, value=0.65, step=0.05)
    case_pack = st.selectbox("Deep-RL-Replenish Case Pack", [6, 12, 24], index=0)
    ageing_wall = st.toggle(
        "🍅 Fresh-Grade Ageing Source Wall",
        value=False,
        help="Simulates short shelf-life signals from Fresh-Grade raising the perishable cost weight",
    )

    st.markdown("---")
    st.markdown("**Samir Sandhwar** | Retail AI Mesh")
    st.markdown("[GitHub: Assortment-OT](https://github.com/findsamirks-commits/Assortment-OT)")

# -----------------------------------------------------------------------------
# Run Optimization
# -----------------------------------------------------------------------------
catalog_df, segments, target_weights = generate_city_shift_catalog(
    seed=7,
    produce_shift=produce_share,
    dairy_target_share=dairy_share,
)

perish_weight = 0.20
if ageing_wall:
    rng = np.random.default_rng(7)
    synth_days = np.where(
        catalog_df["perishable"] == 1,
        rng.uniform(1.5, 4.5, size=len(catalog_df)),
        rng.uniform(30.0, 90.0, size=len(catalog_df)),
    )
    catalog_df, perish_weight = apply_fresh_grade_signals(
        catalog_df,
        days_to_expire=synth_days,
        cutoff_days=3.0,
        base_perishable_weight=0.20,
        ageing_multiplier=1.5,
    )

planner = AssortmentPlanner(
    reg=reg,
    tau=tau,
    max_facings=max_facings,
    max_perishable_lines=max_perishable,
    cost_weights=CostWeights(embedding=1.0, price=0.25, perishable=perish_weight, margin=0.30),
)
output = planner.fit(catalog_df, segments, target_weights)

# -----------------------------------------------------------------------------
# Top KPI Cards
# -----------------------------------------------------------------------------
comp = output.comparison_df.set_index("policy")
ot_row = comp.loc["Assortment-OT"]
cp_row = comp.loc["Copy top sellers"]
qt_row = comp.loc["Category quota"]

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "OT Demand Covered",
    f"{ot_row['demand_coverage']*100:.1f}%",
    delta=f"{(ot_row['demand_coverage'] - cp_row['demand_coverage'])*100:+.1f}% vs Copy-Top",
)
k2.metric(
    "OT Category-Mix L1 Error",
    f"{ot_row['category_mix_error']:.2f}",
    delta=f"{ot_row['category_mix_error'] - cp_row['category_mix_error']:+.2f} vs Copy-Top",
    delta_color="inverse",
)
k3.metric(
    "OT Margin Captured",
    f"₹{ot_row['margin_inr']:,.0f}",
    delta=f"₹{ot_row['margin_inr'] - cp_row['margin_inr']:+,.0f} vs Copy-Top",
)
ot_mix = ot_row["category_counts"]
k4.metric(
    "Surviving Shelf Mix",
    f"{ot_mix.get('Produce', 0)}P / {ot_mix.get('Grocery', 0)}G / {ot_mix.get('Dairy', 0)}D",
    delta=f"{ot_row['perishable_lines']} Perishable Lines",
)

# -----------------------------------------------------------------------------
# Heatmap + Policy Comparison
# -----------------------------------------------------------------------------
col_heat, col_comp = st.columns([0.52, 0.48])

with col_heat:
    st.subheader("🗺️ Transported Demand Mass (Category × Segment)")
    heat_df = output.category_segment_mass
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    mat = heat_df.to_numpy(dtype=np.float64)
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto")

    ax.set_xticks(np.arange(len(heat_df.columns)))
    ax.set_yticks(np.arange(len(heat_df.index)))
    ax.set_xticklabels([f"Seg: {c}" for c in heat_df.columns], fontsize=10, fontweight="bold")
    ax.set_yticklabels([f"SKU: {r}" for r in heat_df.index], fontsize=10, fontweight="bold")

    thresh = mat.max() * 0.55 if mat.max() > 0 else 1.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            color = "white" if mat[i, j] > thresh else "#0F172A"
            ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", color=color, fontweight="bold")

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)

with col_comp:
    st.subheader("📊 Policy Comparison Table")
    display_comp = output.comparison_df.copy()
    display_comp["Destination Covered"] = (display_comp["demand_coverage"] * 100).round(1).astype(str) + "%"
    display_comp["Margin (₹)"] = display_comp["margin_inr"].map(lambda x: f"₹{x:,.0f}")
    display_comp["Shelf Composition"] = display_comp["category_counts"].map(
        lambda d: ", ".join([f"{k}: {v}" for k, v in d.items() if v > 0])
    )
    st.dataframe(
        display_comp[["policy", "Destination Covered", "category_mix_error", "Margin (₹)", "Shelf Composition"]].rename(
            columns={"policy": "Policy", "category_mix_error": "Mix L1 Error"}
        ),
        hide_index=True,
    )

# -----------------------------------------------------------------------------
# Surviving Shelf + Deep-RL-Replenish Seed
# -----------------------------------------------------------------------------
st.markdown("---")
tab_ot, tab_cp, tab_seed = st.tabs([
    "🏆 Surviving OT Shelf",
    "📋 Copy-Top Source Ranking Shelf",
    "🔁 Deep-RL-Replenish Reorder Seed",
])

with tab_ot:
    st.dataframe(
        output.assortment_df[
            ["sku_id", "sku_name", "category", "price", "margin", "perishable", "source_demand", "target_demand", "transported_mass"]
        ],
        hide_index=True,
    )

with tab_cp:
    cp_df = catalog_df[output.copy_top_mask].sort_values("source_demand", ascending=False)
    st.dataframe(
        cp_df[["sku_id", "sku_name", "category", "price", "margin", "perishable", "source_demand", "target_demand"]],
        hide_index=True,
    )

with tab_seed:
    seed_df = compute_reorder_seed(
        transported_mass=output.plan_matrix.sum(axis=1),
        selected_mask=output.selected_mask,
        case_pack=case_pack,
        catalog_df=catalog_df,
    )
    st.caption(f"Weekly transported mass rounded up to case packs of {case_pack} units for Day-1 hub inventory.")
    st.dataframe(seed_df, hide_index=True)

st.download_button(
    "💾 Download Launch Assortment (CSV)",
    data=output.assortment_df.to_csv(index=False),
    file_name="assortment_ot_launch.csv",
    mime="text/csv",
)
