"""Facing and Cold-Chain Knapsack Assortment Selector."""

import numpy as np


def select_assortment_knapsack(
    mass: np.ndarray,
    facings: np.ndarray,
    perishable: np.ndarray,
    max_facings: int = 12,
    max_perishable_lines: int = 8,
) -> np.ndarray:
    """Greedy knapsack selecting SKUs by transported demand mass per facing slot.

    A SKU earns its facing only if it has positive mass, fits within remaining
    shelf facings, and (if perishable) respects the cold-chain line cap.
    """
    mass_arr = np.asarray(mass, dtype=np.float64)
    facings_arr = np.maximum(np.asarray(facings, dtype=int), 1)
    perish_arr = np.asarray(perishable, dtype=int)

    n = len(mass_arr)
    selected = np.zeros(n, dtype=bool)
    value_per_slot = mass_arr / facings_arr
    order = np.argsort(-value_per_slot, kind="mergesort")

    used_facings = 0
    used_perishable = 0

    for idx in order:
        if mass_arr[idx] <= 0.0:
            continue
        f_need = int(facings_arr[idx])
        is_perish = int(perish_arr[idx]) == 1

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
