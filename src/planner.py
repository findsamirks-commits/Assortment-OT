"""AssortmentPlanner: End-to-End Entropic OT Solver, Shelf Knapsack, and Baseline Benchmark."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.assortment import select_assortment_knapsack
from src.baselines import category_quota_assortment, copy_top_assortment
from src.cost import CostWeights, build_cost_matrix
from src.eval import evaluate_policy
from src.sinkhorn import SinkhornResult, solve_transport


@dataclass
class PlannerOutput:
    plan_matrix: np.ndarray
    cost_matrix: np.ndarray
    transport_result: SinkhornResult
    selected_mask: np.ndarray
    copy_top_mask: np.ndarray
    quota_mask: np.ndarray
    assortment_df: pd.DataFrame
    comparison_df: pd.DataFrame
    category_segment_mass: pd.DataFrame


class AssortmentPlanner:
    """Computes an optimal-transport assortment launch plan and compares against heuristics."""

    def __init__(
        self,
        reg: float = 0.08,
        tau: Optional[float] = 0.65,
        max_facings: int = 12,
        max_perishable_lines: int = 8,
        cost_weights: Optional[CostWeights] = None,
        max_iter: int = 600,
        tol: float = 1e-9,
    ):
        self.reg = reg
        self.tau = tau
        self.max_facings = max_facings
        self.max_perishable_lines = max_perishable_lines
        self.cost_weights = cost_weights or CostWeights()
        self.max_iter = max_iter
        self.tol = tol

    def fit(
        self,
        catalog_df: pd.DataFrame,
        segments: list[str],
        target_segment_weights: np.ndarray,
    ) -> PlannerOutput:
        """Solves the OT problem and cuts the resulting plan to shelf and cold-chain limits."""
        n_skus = len(catalog_df)
        total_source = float(catalog_df["source_demand"].sum())
        total_mass = total_source if total_source > 0.0 else float(n_skus)

        # Every candidate SKU offers uniform supply; source velocity is baseline only
        a = np.full(n_skus, total_mass / n_skus, dtype=np.float64)
        weights_norm = np.asarray(target_segment_weights, dtype=np.float64)
        weights_norm = weights_norm / max(float(weights_norm.sum()), 1e-12)
        b = weights_norm * total_mass

        cost_mat = build_cost_matrix(catalog_df, segments, weights=self.cost_weights)
        ot_res = solve_transport(
            a=a,
            b=b,
            cost_matrix=cost_mat,
            reg=self.reg,
            tau=self.tau,
            max_iter=self.max_iter,
            tol=self.tol,
        )

        sku_mass = ot_res.plan.sum(axis=1)
        facings = catalog_df["facings"].to_numpy(dtype=int)
        perishable = catalog_df["perishable"].to_numpy(dtype=int)

        ot_mask = select_assortment_knapsack(
            mass=sku_mass,
            facings=facings,
            perishable=perishable,
            max_facings=self.max_facings,
            max_perishable_lines=self.max_perishable_lines,
        )
        copy_mask = copy_top_assortment(
            catalog_df, max_facings=self.max_facings, max_perishable_lines=self.max_perishable_lines
        )
        quota_mask = category_quota_assortment(
            catalog_df, max_facings=self.max_facings, max_perishable_lines=self.max_perishable_lines
        )

        # Build output tables
        scored_df = catalog_df.copy()
        scored_df["transported_mass"] = np.round(sku_mass, 2)
        scored_df["mass_per_facing"] = np.round(sku_mass / np.maximum(facings, 1), 2)
        scored_df["selected_ot"] = ot_mask
        scored_df["selected_copy_top"] = copy_mask
        scored_df["selected_quota"] = quota_mask

        assortment_df = (
            scored_df[scored_df["selected_ot"]]
            .sort_values("mass_per_facing", ascending=False)
            .reset_index(drop=True)
        )

        eval_rows = [
            evaluate_policy("Assortment-OT", ot_mask, catalog_df, segments, weights_norm),
            evaluate_policy("Copy top sellers", copy_mask, catalog_df, segments, weights_norm),
            evaluate_policy("Category quota", quota_mask, catalog_df, segments, weights_norm),
        ]
        comparison_df = pd.DataFrame(eval_rows)

        # Aggregate transported mass by SKU category (rows) and destination segment (cols)
        plan_df = pd.DataFrame(ot_res.plan, columns=segments)
        plan_df["category"] = catalog_df["category"].to_numpy()
        category_segment_mass = plan_df.groupby("category", sort=False)[segments].sum()

        return PlannerOutput(
            plan_matrix=ot_res.plan,
            cost_matrix=cost_mat,
            transport_result=ot_res,
            selected_mask=ot_mask,
            copy_top_mask=copy_mask,
            quota_mask=quota_mask,
            assortment_df=assortment_df,
            comparison_df=comparison_df,
            category_segment_mass=category_segment_mass,
        )
