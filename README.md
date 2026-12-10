# Assortment-OT — move a city's demand, don't copy its bestsellers

> A new dark store is not a smaller copy of Gurgaon. **Assortment-OT** computes an entropic optimal-transport plan (Sinkhorn) that moves source-city demand onto the new city's customer segments, then cuts that plan to the shelf, facing, and cold-chain limits of the launch.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://asortment-ot-6eaoapyc3aiucyvjrzadrj.streamlit.app/)
[![Live Demo](https://img.shields.io/badge/demo-live-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://asortment-ot-6eaoapyc3aiucyvjrzadrj.streamlit.app/)
[![GitHub](https://img.shields.io/badge/GitHub-findsamirks--commits-black?style=flat&logo=github)](https://github.com/findsamirks-commits/Assortment-OT)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Sinkhorn-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> 🌐 **Live Interactive Streamlit Demo:** [asortment-ot-6eaoapyc3aiucyvjrzadrj.streamlit.app](https://asortment-ot-6eaoapyc3aiucyvjrzadrj.streamlit.app/)

---

## 📖 About Assortment-OT

**Assortment-OT** solves the **cold-start dark-store assortment launch** problem for quick-commerce expansion. Instead of cloning a mature hub's historical top-sellers into a demographically different launch city, it formulates SKU-to-segment demand transfer as an **unbalanced entropic Optimal Transport (Sinkhorn)** problem:

* **Uniform Supply Marginal:** Candidate SKUs offer uniform supply so source-city dairy velocity cannot hijack the destination plan.
* **Composite Retail Ground Cost:** Combines semantic distance in `CLIP-Catalog` embedding space, price alignment, perishable risk penalties (`Fresh-Grade`), and unit-margin preference.
* **Shelf & Cold-Chain Knapsack:** Cuts the transported mass matrix $P$ down to facing and chiller limits (`max_facings`, `max_perishable_lines`) and emits case-pack rounded `reorder_seed` quantities for `Deep-RL-Replenish`.

---

## The decision

Copying the source city's top sellers stocks the wall those customers already buy. The new city has a different mix. Optimal transport asks a different question: *what is the cheapest way to carry the old city's demand mass onto the new city's segments?*

Cheap, here, means close in embedding space (`CLIP-Catalog` geometry, or any SKU embedding), close in price, not about to spoil, and slightly preferred when the unit margin is higher. Every candidate SKU offers the same supply. The destination segment mix is the demand. The Sinkhorn plan is a matrix $P$: rows are candidate SKUs, columns are destination segments, and $P_{ij}$ is how much of segment $j$ SKU $i$ should carry. Source-city velocity is the copy-top baseline, not the transport marginal — using source sales as the transport marginal forces row sums back to source sales and collapses the shelf to copy-top.

The shelf is then a knapsack on that mass. A SKU earns its facing only if it carries destination demand per slot, and only while the perishable-line cap still has room.

## Benchmark: Synthetic City Shift (Seed 7)

Source city (dairy-heavy) → Destination city (produce-heavy), shared 40-SKU catalog, 12-facing launch shelf, 8-line cold-chain cap:

| Policy | Destination demand covered | Category-mix L1 error | Margin on destination units | Shelf Composition |
|---|---:|---:|---:|---|
| **Assortment-OT** | **37%** | **0.21** | **₹18,895** | **8 Produce, 4 Grocery** |
| Copy top sellers | 26% | 1.14 | ₹10,315 | 8 Dairy, 4 Grocery |
| Category quota | 33% | 0.97 | ₹13,217 | 7 Dairy, 1 Produce, 4 Grocery |

The transport shelf adapts automatically to **8 produce lines and 4 grocery lines**, while copy-top stays locked onto the source city's dairy ranking.

## What is new

| Already on the profile | This repo |
|---|---|
| Detection, ViT, CLIP, GNN, SASRec, two-tower, TFT, DistilBERT, DragonNet, PPO | Entropic optimal transport |
| Predict a SKU, a basket, a treatment effect, or a reorder quantity | Decide which SKUs deserve a facing in a city that has not traded yet |
| Copy a ranking | Move a distribution |

## Layout

```
Assortment-OT/
├── configs/assortment.yaml          # regularization, shelf caps, cost weights
├── data/README.md                   # catalog CSV contract
├── notebooks/01_city_shift.ipynb    # synthetic Gurgaon → new city
├── src/
│   ├── sinkhorn.py                  # balanced + unbalanced log-domain Sinkhorn
│   ├── cost.py                      # embedding, price, perishable, margin
│   ├── assortment.py                # facing and cold-chain knapsack
│   ├── baselines.py                 # copy-top and category-quota
│   ├── planner.py                   # fit + comparison table
│   ├── plan.py                      # CLI
│   ├── eval.py                      # coverage, category L1, margin captured
│   ├── mesh_bridge.py               # CLIP embeddings, Fresh-Grade, reorder seed
│   └── data.py                      # synthetic city shift + CSV loader
├── app/streamlit_app.py             # transport heatmap + shelf sliders
├── tests/test_sinkhorn.py           # 10 unit tests
└── docs/architecture.md
```

## Quickstart

```bash
cd Assortment-OT
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt

python -m src.plan --config configs/assortment.yaml
pytest tests/ -v
streamlit run app/streamlit_app.py
```

Pass a real catalog when you have one:

```bash
python -m src.plan --catalog data/catalog.csv --out assortment.csv
```

## Demo

The Streamlit app starts from the same synthetic shift. Move the destination toward produce or back toward dairy, tighten the facing cap, and lower the perishable-line cap. The heatmap shows demand mass by category and segment, and the table beneath it shows the shelf that survives the cut alongside the `Deep-RL-Replenish` reorder seed.

## Mesh

- **CLIP-Catalog** (`apply_clip_embeddings`) replaces `emb_*` with catalog embeddings; ground cost becomes distance in that space.
- **Fresh-Grade** (`apply_fresh_grade_signals`) marks SKUs with `days_to_expire <= cutoff` as perishable and raises the perishable cost weight when the source wall is ageing.
- **Deep-RL-Replenish** (`compute_reorder_seed`) rounds transported weekly mass up to integer case packs for the new hub's Day-1 inventory policy.

## Method, in one line

Unbalanced Sinkhorn with KL marginal weight `tau`, then a greedy knapsack on transported mass per facing. Unbalanced transport is the point: a new city does not have to absorb every unit the old city sold.

## References

- Cuturi (2013) — *Sinkhorn Distances: Lightspeed Computation of Optimal Transport*
- Peyré & Cuturi — *Computational Optimal Transport*
- Chizat, Peyré, Schmitzer, Vialard (2018) — *Scaling Algorithms for Unbalanced Optimal Transport*
- Kantorovich (1942) — *On the translocation of masses*

## License

MIT. See [LICENSE](LICENSE).

Built by [Samir Sandhwar](https://github.com/findsamirks-commits). The assortment-transfer piece of the retail mesh, next to CLIP-Catalog, Fresh-Grade, and Deep-RL-Replenish.
