# Catalog CSV

`python -m src.plan --catalog data/catalog.csv` expects these columns:

| Column | Meaning |
|---|---|
| `sku_id` | Stable SKU id |
| `category` | Category label. Segment prototypes are the mean embedding of each category, in first-seen order. |
| `price` | Selling price |
| `margin` | Unit margin in the same currency |
| `facings` | Facings (or slots) this SKU consumes |
| `perishable` | 1 if the line counts against the cold-chain cap |
| `source_demand` | Weekly units in the source city |
| `target_demand` | Optional. Held-out destination units, used only for the score table. |
| `emb_0` … `emb_k` | SKU embedding. Two columns are enough. CLIP-Catalog vectors drop in here. |

`configs/assortment.yaml` → `target.segment_weights` must have one number per distinct category, in the order those categories first appear in the file. The synthetic demo ignores this file and builds both cities in `src/data.py`.

Do not commit real demand extracts. `data/*.csv` is gitignored.
