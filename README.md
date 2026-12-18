# Grounding Enterprise Agents with the NVIDIA Agent Knowledge Foundation
### Hands-on lab: a retail merchandising agent

> **"Why did outerwear sales drop in Texas, and what should we do?"**

The lab builds the answer one level at a time. Each notebook adds one part of the Agent Knowledge Foundation. Notebook 07 turns them into tools for a Nemotron agent, and notebook 08 rebuilds that agent so it answers other questions live, with a web screen that shows each step. The levels follow NVIDIA's own five stages: Prepare, Retrieve, Understand, Predict, Optimize.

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
| 08 | `08_interactive_agent` | Any question, live | Eight tools that compute their answers on the spot for any category and region (Auto-Ontology, cuDF, Nemotron Retriever with cuVS, cuML, cuGraph, Kumo, cuOpt), a Nemotron agent, and a web screen (`index.html`) that shows each step as it happens | Grounding check on the answer, optional GPU vs. CPU timing of the two cuDF tools, example questions (broad, what-if, other category); `app.py` runs the same thing outside Jupyter |

Run them in order. Each notebook writes its outputs to `artifacts/`, and the next one reads them. Notebook 08 reads the files saved by 00 to 07. The JSON and Parquet files in `artifacts/` are also what a user interface reads: every level saves its results, timings and chart data there.

## What each component adds, and where the lab measures it
The lab does not ask you to take an advantage on trust. Each component is run next to a simpler alternative, and notebook 07 ends with a scorecard that collects the measured results into one table (`artifacts/scorecard.json`).

| Component | What it adds | Where the lab measures it |
|---|---|---|
| cuDF | DataFrame code on the GPU; also runs under pandas (`cudf.pandas`) and Polars without a rewrite | 01: the same query on GPU and CPU. 00: profiler. 08 section 4: the anomaly scan and sales tools timed on GPU and on pandas |
| Nemotron Parse | Keeps a document's structure (tables, headings, positions), not only its words | 03: parsed table next to plain text extraction |
| Nemotron Embed | Matches a question to a passage by meaning, not shared words | 03: scorecard against a word-match baseline. 08: `search_documents` returns passages with file and page |
| Nemotron Rerank | Reorders candidates so the best evidence comes first | 03: scorecard, before and after reranking |
| cuVS | Vector search that stays fast as the document store grows; exact, graph and compressed indexes; filtered search | 03: one million vectors against NumPy on the CPU, with recall |
| Auto-Ontology | One certified definition per business term, used by every later level; questions in business words become SQL | 02: units counted under each definition; SQL checked against the certified rule |
| cuML | scikit-learn-style algorithms on the GPU | 04: k-means on every shopper against scikit-learn |
| cuGraph | Graph analytics on the GPU at the size of the full purchase history | 04: PageRank against NetworkX on one million edges; full-graph timing |
| Kumo-Forecast | A forecast with no training run and no feature engineering | 05: error against two baselines; three backtests. 08: `forecast_demand` for any category |
| Kumo-Relational | A prediction straight from related tables, written as one line of PQL | 05 Part B: scored on the same held-out weeks |
| cuOpt | Turns a forecast and business rules into a plan, fast enough to re-plan on demand | 06: time for ten what-if plans; plan against a nearest-store rule; shadow prices. 08: `plan_transfers` re-solves for a what-if shipping cap |
| Nemotron LLM | Chooses the tools and writes an answer whose numbers trace back to tool results | 07, 08: tool-call trace and grounding check on the numbers in the answer |

Supporting software that is not part of the Agent Knowledge Foundation: DuckDB (the database Auto-Ontology reads), pypdfium2 and Pillow (render PDF pages for Nemotron Parse), requests and openai (API calls), matplotlib (charts), reportlab and kaggle (build the PDFs and download data in notebook 00).

## Data
- **Real:** H&M Personalized Fashion Recommendations (Kaggle): 31M transactions, 105K articles, 1.37M customers, Sep 2018 – Sep 2020.
- **Synthetic, made in notebook 00:**
  - **14-store US network.** H&M has no store or region data, so every customer gets a home store.
  - **The planted story.** Houston and Dallas lose 35% of outerwear units in weeks 44–46 of 2019, and 40% of those shoppers buy knitwear instead.
  - **Inventory snapshot.**
  - **Three PDFs:** promo calendar, supplier agreement (with a delivery-delay amendment), and inter-store transfer policy.
- **Dollar figures.** H&M prices are anonymized, so dollar amounts use `PRICE_SCALE = 1000` in `akf.py` and are illustrative.

H&M keeps going after the story's "today" (Nov 17, 2019), so notebook 05 scores the forecast against what actually happened.

## Setup
1. **Hardware and OS:** Linux x86_64 with an NVIDIA GPU. 24 GB or more handles all 31M rows; set `SAMPLE_FRAC` in notebook 00 for smaller GPUs. Python 3.11 or later.
2. **Install packages:** `pip install -r requirements.txt` (see the file for CUDA 12 vs 13 and the optional Polars packages).
3. **NVIDIA API key:** `export NVIDIA_API_KEY=nvapi-...` from https://build.nvidia.com. It covers Nemotron Parse, Embed, Rerank and the LLM.
4. **Kaggle:** put credentials in `~/.kaggle/kaggle.json` and accept the H&M competition rules. `export KAGGLE_API_TOKEN=KGAT-...`
5. **Auto-Ontology (notebook 02):** Docker plus the steps in that notebook, then `export AUTO_ONTOLOGY_API_TOKEN=auto_ontology_...`. If the service isn't running, notebook 02 applies the contract rule with DuckDB and says so.
6. **Kumo-Forecast (notebook 05):** its own environment, set up as described at the top of that notebook. Notebook 05 runs it five times (the forecast, a lost-sales estimate and three backtests).
7. **Kumo-Relational (optional, notebook 05 Part B):** `export KUMO_RELATIONAL_URL=...` pointing at a Kumo-Relational NIM.
8. **CPU comparisons (notebook 04):** scikit-learn and NetworkX, if installed. The cells skip themselves if either is missing.
9. **CPU vs. GPU timing (notebook 08 / `app.py`):** record the CPU timings first, then launch the web screen to see the CPU/GPU comparison:
   ```bash
   python app.py --lab . --prepare
   python app.py --lab . --record-cpu
   python app.py --lab . --port 8050

   python app.py --lab . --scale 2 --record-cpu
   python app.py --lab . --scale 2

   ```

Model IDs and endpoints live at the top of `akf.py`. Override them with environment variables (`AKF_LLM_MODEL`, `AKF_EMBED_MODEL`, `AKF_RERANK_MODEL`, `AKF_PARSE_MODEL`) if they change.
