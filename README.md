# Grounding Enterprise Agents with the NVIDIA Agent Knowledge Foundation
### Hands-on lab: a retail merchandising agent

> **"Why did outerwear sales drop in Texas, and what should we do?"**

The lab builds the answer one level at a time. Each notebook adds one part of the Agent Knowledge Foundation, and the last one turns them into tools for a Nemotron agent. The levels follow NVIDIA's own five stages: Prepare, Retrieve, Understand, Predict, Optimize.

Every notebook has two layers. The **main path** answers the level's question in a few cells. The **"Going deeper"** sections show more of each library on the same data: scale, comparisons with a CPU or no-model baseline, what-if runs and checks. You can skip them and the lab still runs end to end.

| # | Notebook | Question | Main path | Going deeper |
|---|---|---|---|---|
| 00 | `00_setup_and_data` | Data prep | cuDF (`cudf.pandas`), synthetic stores, inventory and PDFs | `cudf.pandas` profiler |
| 01 | `01_what_happened_cudf` | What happened? | **cuDF** group-by over 31M rows | Anomaly scan over every state and category, GPU vs. CPU timing, Polars GPU engine (optional) |
| 02 | `02_shared_vocabulary_auto_ontology` | Are we counting the right thing? | **Auto-Ontology** certified definition | Global search, coverage check, inferred joins, reviewed SQL attribute, naive vs. certified overlap, a business question checked against its SQL, YAML export |
| 03 | `03_why_retrieval` | Why did it happen? | **Nemotron Parse, Embed, cuVS, Rerank** | Page layout and table extraction vs. plain text, retrieval scorecard with a word-match baseline, filtered search, cuVS at one million vectors |
| 04 | `04_where_demand_went_cuml_cugraph` | Where did demand go? | **cuML** k-means, **cuGraph** PageRank | Silhouette-based k, 1.3M-shopper segmentation (PCA, k-means, UMAP) with a scikit-learn timing, personalized PageRank, Louvain, PageRank on the full purchase graph with a NetworkX timing |
| 05 | `05_forecast_kumo` | What happens next? | **Kumo-Forecast** (+ optional **Kumo-Relational** PQL) | Two baselines, promo-calendar adjustment, lost-sales estimate, backtests, Kumo-Relational scored on the same weeks |
| 06 | `06_rebalance_cuopt` | What should we do? | **cuOpt** MILP, constraints taken from the policy PDF | Shadow prices, shipping-cap sweep, truck model, 3,200-variable chain model compared with a nearest-store rule, truck routing |
| 07 | `07_merchandising_agent` | All of it | Nemotron LLM with tool calling | Live what-if tool, tool-call trace, grounding check, scorecard of what each component added |

Run them in order. Each notebook writes its outputs to `artifacts/`, and the next one reads them. The JSON and Parquet files in `artifacts/` are also what a user interface reads: every level saves its results, timings and chart data there.

## What each component adds, and where the lab measures it
The lab does not ask you to take an advantage on trust. Each component is run next to a simpler alternative, and notebook 07 ends with a scorecard that collects the measured results into one table (`artifacts/scorecard.json`).

| Component | What it adds | Where the lab measures it |
|---|---|---|
| cuDF | DataFrame code on the GPU; also runs under pandas (`cudf.pandas`) and Polars without a rewrite | 01: the same query on GPU and CPU. 00: profiler |
| Nemotron Parse | Keeps a document's structure (tables, headings, positions), not only its words | 03: parsed table next to plain text extraction |
| Nemotron Embed | Matches a question to a passage by meaning, not shared words | 03: scorecard against a word-match baseline |
| Nemotron Rerank | Reorders candidates so the best evidence comes first | 03: scorecard, before and after reranking |
| cuVS | Vector search that stays fast as the document store grows; exact, graph and compressed indexes; filtered search | 03: one million vectors against NumPy on the CPU, with recall |
| Auto-Ontology | One certified definition per business term, used by every later level; questions in business words become SQL | 02: units counted under each definition; SQL checked against the certified rule |
| cuML | scikit-learn-style algorithms on the GPU | 04: k-means on every shopper against scikit-learn |
| cuGraph | Graph analytics on the GPU at the size of the full purchase history | 04: PageRank against NetworkX on one million edges; full-graph timing |
| Kumo-Forecast | A forecast with no training run and no feature engineering | 05: error against two baselines; three backtests |
| Kumo-Relational | A prediction straight from related tables, written as one line of PQL | 05 Part B: scored on the same held-out weeks |
| cuOpt | Turns a forecast and business rules into a plan, fast enough to re-plan on demand | 06: time for ten what-if plans; plan against a nearest-store rule; shadow prices |
| Nemotron LLM | Chooses the tools and writes an answer whose numbers trace back to tool results | 07: tool-call trace and grounding check |

Supporting software that is not part of the Agent Knowledge Foundation: DuckDB (the database Auto-Ontology reads), pypdfium2 and Pillow (render PDF pages for Nemotron Parse), requests and openai (API calls), matplotlib (charts), reportlab and kaggle (build the PDFs and download data in notebook 00).

## Data
- **Real:** H&M Personalized Fashion Recommendations (Kaggle): 31M transactions, 105K articles, 1.37M customers, Sep 2018 – Sep 2020.
- **Synthetic, made in notebook 00:**
  - **14-store US network.** H&M has no store or region data, so every customer gets a home store.
  - **The planted story.** Houston and Dallas lose 35% of outerwear units in weeks 44–46 of 2019, and 40% of those shoppers buy knitwear instead.
  - **Inventory snapshot.**
  - **Three PDFs:** promo calendar, supplier agreement (with a delivery-delay amendment), and inter-store transfer policy.

H&M keeps going after the story's "today" (Nov 17, 2019), so notebook 05 scores the forecast against what actually happened.

## Setup
1. **Hardware and OS:** Linux x86_64 with an NVIDIA GPU. 24 GB or more handles all 31M rows; set `SAMPLE_FRAC` in notebook 00 for smaller GPUs. Python 3.11 or later.
2. **Install packages:** `pip install -r requirements.txt` (see the file for CUDA 12 vs 13 and the optional Polars packages).
3. **NVIDIA API key:** `export NVIDIA_API_KEY=nvapi-...` from https://build.nvidia.com. It covers Nemotron Parse, Embed, Rerank and the LLM.
4. **Kaggle:** put credentials in `~/.kaggle/kaggle.json` and accept the H&M competition rules.
5. **Auto-Ontology (notebook 02):** Docker plus the steps in that notebook, then `export AUTO_ONTOLOGY_API_TOKEN=...`. If the service isn't running, notebook 02 applies the contract rule with DuckDB and says so.
6. **Kumo-Forecast (notebook 05):** its own environment, set up as described at the top of that notebook. Notebook 05 runs it five times (the forecast, a lost-sales estimate and three backtests).
7. **Kumo-Relational (optional, notebook 05 Part B):** `export KUMO_RELATIONAL_URL=...` pointing at a Kumo-Relational NIM.
8. **CPU comparisons (notebook 04):** scikit-learn and NetworkX, if installed. The cells skip themselves if either is missing.

Model IDs and endpoints live at the top of `akf.py`. Override them with environment variables (`AKF_LLM_MODEL`, `AKF_EMBED_MODEL`, `AKF_RERANK_MODEL`, `AKF_PARSE_MODEL`) if they change.

## What changed

### Version 3: nothing unused, every advantage measured
- **Removed:** the `structured-data-models` requirement (no notebook imports it; Kumo-Forecast runs from its own environment and Kumo-Relational through its client), the unused `parse_page` function and `PARSE_PROMPT` constant in `akf.py`, and a leftover connection-test cell in notebook 03.
- **Added:** a comparison for each component against a simpler alternative (see the table above), Kumo-Relational scored like Kumo-Forecast, and the scorecard at the end of notebook 07.

### Version 2: fixes to the main path
These came from reading the saved outputs of the first full GPU run.

- **Outerwear is defined by a rule, not a list of product types.** Notebook 02 used to save the product types found in the Outdoor garment group. T-shirts, tops and trousers appear in that group too, so every later notebook counted every T-shirt in the chain as outerwear. The definition is now `garment_group_name = 'Outdoor'`, and notebooks 02, 04, 05 and 07 apply it through `akf.article_ids_for`.
- **Store clustering (04)** compares each store with the typical store, so the shared seasonal decline no longer hides the stores that dropped. It picks the number of clusters by silhouette score.
- **Inventory scale (06).** The `INVENTORY_SCALE = 7` adjustment is gone. It was compensating for the over-broad outerwear count.
- **Forecast tool (07)** accepts city names as well as store ids, and returns a clear error for a store it cannot match.
- **Auto-Ontology (02).** The fallback message no longer says the service is unreachable when it answered without rows. Term lookup uses global search, because `/api/terms?query=` matches term names only.
- **Chunking (`akf.chunk_text`)** no longer starts a chunk in the middle of a table.

## What has and has not been run
The original notebooks ran end to end on a GPU. **The changes in versions 2 and 3 have not been run on a GPU yet.** They were checked two ways:

- **API signatures** for cuDF, cuML, cuGraph, cuVS and cuOpt were checked against the source of the 26.06 releases. Auto-Ontology, Kumo and Nemotron Parse calls were checked against their public repositories and docs.
- **Notebook logic:** 70 of the 101 code cells were executed on CPU with a small synthetic dataset and stand-ins for the GPU libraries and model endpoints. This catches wrong column names, shapes and arithmetic. It does not prove the real libraries accept every call, and the timings it produced mean nothing.

Run the notebooks once on the GPU and check these first:

- **The comparisons are measurements, not promises.** Each prints both sides. If a GPU library does not come out ahead at this data size, the number will say so; raise the data size or drop that row from the demo.
- **Auto-Ontology (02).** The new endpoints (global search, coverage, exploration edges, SQL attributes, export) are called through `ao_try`, which prints a failed call instead of stopping. Their response shapes are printed raw.
- **cuVS filtered search (03).** The cell assumes least-significant-bit-first order in the bitset and asserts that the results respect the filter.
- **cuVS scale test (03).** One million 256-dimension vectors need roughly 4–6 GB of GPU memory. Lower `N_VECTORS` if needed.
- **Nemotron Parse layout (03).** If the hosted model returns no box tokens, the cell says so and skips the drawing.
- **cuOpt (06).** Shadow prices are shown as absolute values and each is checked by a re-solve. `prob.relax()` clears the values stored on the original problem, so run the cells in order.
- **cuOpt routing (06).** The distribution center's coordinates and the truck size and cost are assumptions stated in the cells.
- **Polars GPU engine (01).** Optional; needs `polars` and `cudf-polars`.
- **Dollar figures.** H&M prices are anonymized, so dollar amounts use `PRICE_SCALE = 1000` in `akf.py` and are illustrative.
