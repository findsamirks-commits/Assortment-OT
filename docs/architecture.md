# Assortment-OT Architecture

## 1. Mathematical Formulation

Given $N$ candidate SKUs and $M$ destination customer segments, let:
- $a \in \mathbb{R}_+^N$ be the uniform SKU supply marginal ($a_i = \text{total\_mass} / N$), ensuring source-city velocity does **not** lock the plan into old-city bestsellers.
- $b \in \mathbb{R}_+^M$ be the destination segment demand vector ($\sum_j b_j = \text{total\_mass}$).
- $C \in \mathbb{R}_+^{N \times M}$ be the composite ground cost matrix:
  $$C_{ij} = w_e \tilde{d}_{\text{emb}}(x_i, \mu_j) + w_p \frac{|p_i - \bar{p}_j|}{\Delta p} + w_r r_i + w_m (1 - \tilde{m}_i)$$
  combining semantic embedding distance (`CLIP-Catalog`), segment price alignment, perishable cold-chain penalty, and normalized unit-margin credit.

### Unbalanced Entropic Optimal Transport (Chizat et al., 2018)

We solve for transport matrix $P \in \mathbb{R}_+^{N \times M}$ via log-domain Sinkhorn scaling:
$$\min_{P \ge 0} \langle P, C \rangle + \varepsilon \, \text{KL}(P \| a \otimes b) + \tau \, \text{KL}(P \mathbf{1} \| a) + \tau \, \text{KL}(P^T \mathbf{1} \| b)$$

Why unbalanced? A new city does not have to absorb every SKU's uniform capacity equally; relaxing marginal constraints with KL penalty $\tau$ allows destination demand to concentrate mass on segments' strongest high-margin matches.

---

## 2. Knapsack Shelf Cut

Each SKU accumulates transported demand mass $m_i = \sum_{j=1}^M P_{ij}$.
Candidate SKUs are ranked by demand mass per facing slot ($m_i / f_i$) and greedily packed until either:
1. Total facings reach `max_facings` (default `12`), or
2. Perishable lines reach the cold-chain cap `max_perishable_lines` (default `8`).

---

## 3. Retail Mesh Integration (`src/mesh_bridge.py`)

```
CLIP-Catalog (emb_*) ──┐
                       ├──▶ Assortment-OT (Sinkhorn + Knapsack) ──▶ Deep-RL-Replenish (reorder_seed)
Fresh-Grade (days) ────┘
```

1. **CLIP-Catalog:** Drop-in replacement of `emb_*` columns so ground distances reflect open-vocabulary product similarity.
2. **Fresh-Grade:** Converts remaining days-to-expire $\le \text{cutoff}$ into `perishable = 1` and scales the perishable penalty weight upward when the source wall is ageing.
3. **Deep-RL-Replenish:** Emits `reorder_seed = ceil(transported_mass / case_pack) * case_pack` for selected SKUs as the Day-1 inventory policy prior.
