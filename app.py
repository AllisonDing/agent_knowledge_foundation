"""Merchandising agent: one file for the data, the eight tools, the agent loop and the web server.

Put this file and index.html in the same folder, then:

    python app.py --lab /path/to/agent_knowledge_foundation_v3

and open the address it prints (port 8050 unless you pass --port). The lab folder is the one that holds
akf.py and the artifacts/ directory, so its notebooks 00-06 must have run once, and NVIDIA_API_KEY must be
set. If app.py and index.html sit inside the lab folder, `python app.py` is enough.

    python app.py --lab PATH --prepare

runs notebooks 00-06 for you, unattended, when their results are missing, and then exits. It does not
start the app: run `python app.py --lab PATH` afterwards.
Keys come from the environment (NVIDIA_API_KEY, KAGGLE_API_TOKEN, optionally AUTO_ONTOLOGY_API_TOKEN), and
the one-time Kumo-Forecast setup from notebook 05 must already be done. It continues where it stopped.

    python app.py --lab PATH --record-cpu

loads the same tables with pandas and times the data steps on the CPU (pandas, scikit-learn, NetworkX),
so the screen can show each step's CPU time next to its GPU time. Run it once; it is slow and needs
several GB of memory. scikit-learn, networkx and scipy must be installed for the last two steps.

    python app.py --lab PATH --scale 2 --record-cpu
    python app.py --lab PATH --scale 2

benchmark on a larger dataset: every sale is copied N times, each copy for a new set of shoppers, so
rows and shoppers both grow N times. CPU times are kept per scale. Unit counts on the screen are then
N times the real ones; percentages are unchanged.

How it fits together:
  1. Lab     loads the lab's tables once (cuDF) and turns names such as "outerwear" or "Texas" into data filters
  2. Tools   eight functions; each returns {finding, llm, view}: a sentence, facts for the model, a chart for the screen
  3. Agent   the language model picks tools; run() yields one event per step
  4. Server  sends index.html and streams those events to it (Python standard library only)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

__version__ = "0.2.0"
PAGE = Path(__file__).resolve().parent / "index.html"


# ==================================================================================================
# 1. The lab's data, loaded once and shared by every tool
# ==================================================================================================

STATE_NAMES = {"texas": "TX", "oklahoma": "OK", "california": "CA", "washington": "WA",
               "new york": "NY", "illinois": "IL", "georgia": "GA", "florida": "FL"}


def to_pd(x):
    """cuDF object -> pandas; pandas and numpy objects pass through."""
    return x.to_pandas() if hasattr(x, "to_pandas") else x


class Lab:
    def __init__(self, lab_dir, engine: str = "gpu", scale: int = 1):
        lab_dir = Path(lab_dir).expanduser().resolve()
        if not (lab_dir / "akf.py").exists():
            raise FileNotFoundError(f"{lab_dir} has no akf.py. Point --lab at the lab folder.")
        if str(lab_dir) not in sys.path:
            sys.path.insert(0, str(lab_dir))
        import akf

        self.akf, self.engine, self.dir, self.scale = akf, engine, lab_dir, max(1, int(scale))
        if engine == "gpu":
            try:                        # Load cuVS before cuDF. Where conda and pip CUDA packages are mixed, cuDF
                import cuvs.neighbors   # can load an older nvJitLink first, and cuVS and cuGraph then fail to import.
            except ImportError:
                pass
            import cudf as xdf
        else:
            xdf = pd
        self.today = pd.Timestamp(akf.AS_OF)
        self.xdf, started = xdf, time.time()

        tx = xdf.read_parquet(akf.ART / "transactions.parquet",
                              columns=["t_dat", "week", "customer_idx", "article_id", "store_id"])
        tx = tx[tx["t_dat"] <= self.today]                 # the story only knows what happened up to "today"
        if self.scale > 1:      # benchmark mode: copy every sale for new shoppers, so rows and shoppers both grow
            shoppers = int(tx["customer_idx"].max()) + 1
            tx = xdf.concat([tx.assign(customer_idx=(tx["customer_idx"] + k * shoppers).astype("int32"))
                             for k in range(self.scale)], ignore_index=True)
        articles = xdf.read_parquet(akf.ART / "articles.parquet",
                                    columns=["article_id", "product_type_name", "garment_group_name"])
        stores = xdf.read_parquet(akf.ART / "stores.parquet")
        self.stores_pd = to_pd(stores)
        by_article = to_pd(articles).set_index("article_id")
        self.article_group, self.article_type = by_article["garment_group_name"], by_article["product_type_name"]
        self.groups = sorted(to_pd(articles["garment_group_name"]).dropna().unique().tolist())
        self.types = sorted(to_pd(articles["product_type_name"]).dropna().unique().tolist())
        group_ids = xdf.DataFrame({"garment_group_name": self.groups, "node": list(range(len(self.groups)))})
        group_ids["node"] = group_ids["node"].astype("int32")
        # One wide table for every tool: a sale, its product, its category and its store's state
        self.sales = (tx.merge(articles, on="article_id").merge(group_ids, on="garment_group_name")
                        .merge(stores[["store_id", "state"]], on="store_id"))
        self.rows = int(len(self.sales))
        self.load_seconds = round(time.time() - started, 2)          # reading and joining the tables

        path = akf.ART / "outerwear_definition.json"
        self.definition = akf.load_json(path.name) if path.exists() else None
        self._retriever = None

    # ---- names people use -> what the data calls them -------------------------------------------
    def category(self, name: str) -> dict:
        """A category name -> {label, column, values, certified, source}."""
        key = name.strip().lower()
        d = self.definition
        if d and key in [d["term"].lower(), *[s.lower() for s in d.get("synonyms", [])]]:
            column = d.get("column") or "product_type_name"
            return {"label": d["term"], "column": column, "values": d.get("values") or d["product_types"],
                    "certified": bool(d.get("certified")), "source": d.get("evidence"), "rule": d.get("rule")}
        for column, names in (("garment_group_name", self.groups), ("product_type_name", self.types)):
            hits = [n for n in names if n.lower() == key] or [n for n in names if key in n.lower() or n.lower() in key]
            if hits:
                return {"label": hits[0], "column": column, "values": hits[:1], "certified": False, "source": None,
                        "rule": f"articles.{column} = '{hits[0]}'"}
        raise ValueError(f"Unknown category '{name}'. Use a certified term (outerwear) or a garment group: "
                         + ", ".join(self.groups))

    def region(self, state: str | None = None, stores: list | None = None):
        """-> (label, store ids). Takes a state code or name, or a list of store ids, cities or store names."""
        sp = self.stores_pd
        if stores:
            wanted = [str(s).lower() for s in stores]
            text = (sp["store_id"] + " " + sp["city"] + " " + sp["store_name"]).str.lower()
            ids = sp.loc[[any(w in t for w in wanted) for t in text], "store_id"].tolist()
            if not ids:
                raise ValueError(f"No store matches {stores}. Use a store id such as TX-HOU-01 or a city such as Houston.")
            return ", ".join(sorted(set(sp.loc[sp["store_id"].isin(ids), "city"]))), ids
        if state:
            code = STATE_NAMES.get(state.strip().lower(), state.strip().upper())
            ids = sp.loc[sp["state"] == code, "store_id"].tolist()
            if not ids:
                raise ValueError(f"No stores in '{state}'. States with stores: {', '.join(sorted(set(sp['state'])))}")
            return code, ids
        raise ValueError("Give a state (for example TX) or a list of stores.")

    def city(self, store_id: str) -> str:
        return str(self.stores_pd.set_index("store_id").loc[store_id, "store_name"])

    @property
    def xp(self):
        """The array library that matches the engine: CuPy on the GPU, NumPy on the CPU."""
        if self.engine == "gpu":
            import cupy
            return cupy
        import numpy
        return numpy

    @property
    def retriever(self):
        if self._retriever is None:
            self._retriever = self.akf.DocRetriever()      # Nemotron Embed -> cuVS -> Nemotron Rerank
        return self._retriever

# ==================================================================================================
# 2. The tools. Each takes the Lab plus plain arguments and returns {finding, llm, view}.
#    Every data step runs on either engine: cuDF, cuML, cuGraph and CuPy on the GPU; pandas, scikit-learn,
#    NetworkX and NumPy on the CPU.
# ==================================================================================================

WINDOW_WEEKS, BASE_WEEKS = 3, 4          # "during" = the last 3 complete weeks; "before" = the 4 weeks before them


def _last_week(today):
    """Monday of the last complete week (weeks run Monday to Sunday)."""
    monday = today.normalize() - pd.Timedelta(days=today.weekday())
    return monday if today.weekday() == 6 else monday - pd.Timedelta(weeks=1)


def _windows(lab):
    last = _last_week(lab.today)
    during = last - pd.Timedelta(weeks=WINDOW_WEEKS - 1)
    before = during - pd.Timedelta(weeks=BASE_WEEKS)
    return before, during, last          # before <= week < during is "before"; during <= week <= last is "during"


def _iso(ts):
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


# ------------------------------------------------------------------ Auto-Ontology: business terms
def define_term(lab, term: str):
    try:
        c = lab.category(term)
    except ValueError:
        return {"finding": f"No definition for '{term}'.",
                "llm": {"term": term, "found": False, "known_garment_groups": lab.groups,
                        "note": "Use one of the known garment groups, or ask a merchandiser to certify a new term."},
                "view": {"kind": "terms", "term": term, "found": False, "groups": lab.groups}}
    d = lab.definition or {}
    synonyms = d.get("synonyms", []) if c["certified"] else []
    finding = (f"'{c['label']}' is certified: {c['rule']}." if c["certified"]
               else f"'{c['label']}' has no certified definition. Using {c['rule']} for now.")
    return {"finding": finding,
            "llm": {"term": c["label"], "found": True, "certified": c["certified"], "rule": c["rule"],
                    "synonyms": synonyms, "evidence": c["source"]},
            "view": {"kind": "terms", "term": c["label"], "found": True, "certified": c["certified"],
                     "rule": c["rule"], "synonyms": synonyms, "source": c["source"],
                     "how": d.get("source") if c["certified"] else None}}


# ------------------------------------------------------------------ cuDF: scan every state and category
def scan_anomalies(lab, weeks: int = 6):
    """Score every state x garment group against the typical state, last `weeks` weeks vs the 8 before."""
    last = _last_week(lab.today)
    first = last - pd.Timedelta(weeks=weeks + 8 - 1)
    # The heavy step: every sale in the history, counted by week, state and category, with distinct shoppers
    full = to_pd(lab.sales.groupby(["week", "state", "garment_group_name"])
                 .agg({"article_id": "count", "customer_idx": "nunique"}).reset_index()
                 ).rename(columns={"article_id": "units", "customer_idx": "shoppers"})
    full = full[full["week"] <= last]
    wk = full[full["week"] >= first]
    # Small from here on (weeks x states x categories), so the scoring is plain pandas on either engine
    units = wk.pivot_table(index="week", columns=["garment_group_name", "state"], values="units", fill_value=0).sort_index()
    base = units.iloc[:-weeks].mean()
    floor = 150 * lab.scale                                             # copied data: same series as unscaled
    units, base = units.loc[:, base >= floor], base[base >= floor]      # tiny series are too noisy to score
    index = units / base                                                # each state: its own earlier level = 1
    typical = index.T.groupby(level="garment_group_name").median().T    # the typical state, per category and week
    rel = index.div(typical, axis=1, level="garment_group_name")        # seasonality and chain-wide moves cancel out
    before, scan = rel.iloc[:-weeks], rel.iloc[-weeks:]
    noise = pd.concat([before.std(), (lab.scale / base) ** 0.5], axis=1).max(axis=1)      # never below the noise of counting (copies add no information)
    z = (scan - before.mean()) / noise
    hot = z.where(z.abs() > 3)
    out = pd.DataFrame({"pct": (rel.iloc[-WINDOW_WEEKS:].mean() / before.mean() - 1) * 100,
                        "weeks_flagged": hot.notna().sum(), "worst_z": z.abs().max(),
                        "first_week": hot.apply(lambda col: col.first_valid_index())})
    out["flagged"] = (out["weeks_flagged"] >= 2) | (out["worst_z"] >= 5)
    out = out.reset_index()

    states = list(dict.fromkeys(lab.stores_pd["state"]))
    pct = out.pivot(index="garment_group_name", columns="state", values="pct").reindex(index=lab.groups, columns=states)
    flag = out.pivot(index="garment_group_name", columns="state", values="flagged").reindex(index=lab.groups, columns=states)
    cells = [[{"pct": None if pd.isna(pct.loc[g, st]) else round(float(pct.loc[g, st])),
               "flagged": False if pd.isna(flag.loc[g, st]) else bool(flag.loc[g, st])} for st in states] for g in lab.groups]
    top = out[out["flagged"]].sort_values(["weeks_flagged", "worst_z"], ascending=False).head(8)
    flagged = [{"category": r["garment_group_name"], "state": r["state"], "change_vs_typical_state_pct": round(float(r["pct"]), 1),
                "weeks_flagged": int(r["weeks_flagged"]), "first_week_flagged": _iso(r["first_week"]),
                **_context(full, r["garment_group_name"], r["state"], last)}
               for _, r in top.iterrows()]
    n = int(len(out))
    if flagged:
        f = flagged[0]
        finding = (f"{int(out['flagged'].sum())} of {n} state and category series are unusual. The largest: "
                   f"{f['category']} in {f['state']}, {f['change_vs_typical_state_pct']:+.0f}% against the typical state.")
    else:
        finding = f"Nothing unusual: all {n} state and category series are within their normal range."
    return {"finding": finding,
            "llm": {"series_scanned": n, "weeks_scanned": weeks, "sales_rows_read": lab.rows,
                    "weeks_of_history": int(full["week"].nunique()), "flagged": flagged,
                    "method": "each state's units per garment group, relative to the typical (median) state and to the 8 weeks before"},
            "view": {"kind": "heatmap", "states": states, "groups": lab.groups, "cells": cells, "top": flagged,
                     "series": n, "weeks": weeks, "rows": lab.rows, "history_weeks": int(full["week"].nunique())}}


def _context(full, category, state, last):
    """Two more facts for a flagged series, both from the full history: against last year, and shoppers."""
    f = full[full["garment_group_name"] == category]

    def share(end):                 # the state's share of the chain's units for this category, over 3 weeks
        w = f[(f["week"] > end - pd.Timedelta(weeks=WINDOW_WEEKS)) & (f["week"] <= end)]
        total = w["units"].sum()
        return w.loc[w["state"] == state, "units"].sum() / total if total else 0

    now, last_year = share(last), share(last - pd.Timedelta(weeks=52))
    st = f[f["state"] == state].set_index("week")["shoppers"]
    during = last - pd.Timedelta(weeks=WINDOW_WEEKS - 1)
    b = st[(st.index >= during - pd.Timedelta(weeks=BASE_WEEKS)) & (st.index < during)].mean()
    d = st[st.index >= during].mean()
    return {"share_of_chain_vs_same_weeks_last_year_pct": round(float((now / last_year - 1) * 100), 1) if last_year else None,
            "shoppers_per_week_change_pct": round(float((d / b - 1) * 100), 1) if b and b == b else None}


# ------------------------------------------------------------------ cuDF: measure one category in one region
def measure_sales(lab, category: str, state: str | None = None, stores: list | None = None):
    cat = lab.category(category)
    label, ids = lab.region(state, stores)
    before, during, last = _windows(lab)
    s = lab.sales
    s = s[s[cat["column"]].isin(cat["values"]) & (s["week"] > last - pd.Timedelta(weeks=12)) & (s["week"] <= last)]
    s = s.assign(in_region=s["store_id"].isin(ids))
    g = to_pd(s.groupby(["week", "in_region"]).agg({"article_id": "count", "customer_idx": "nunique"}).reset_index())
    wk = g.pivot(index="week", columns="in_region", values="article_id").fillna(0).sort_index()
    sh = g.pivot(index="week", columns="in_region", values="customer_idx").fillna(0).sort_index()
    r = s[s["in_region"] & (s["week"] >= before)]
    by_store = to_pd(r.assign(period=r["week"] >= during).groupby(["store_id", "period"]).size().reset_index(name="units"))

    def change(col):
        if col not in wk.columns:
            return None
        b = wk.loc[(wk.index >= before) & (wk.index < during), col].mean()
        d = wk.loc[wk.index >= during, col].mean()
        return {"before": round(float(b), 1), "during": round(float(d), 1), "pct": round(float((d / b - 1) * 100), 1) if b else None}

    region, rest = change(True), change(False)
    if region is None:
        raise ValueError(f"No {cat['label']} sales in {label} in the last 12 weeks.")
    # Fewer shoppers, or fewer units per shopper?
    sb = float(sh.loc[(sh.index >= before) & (sh.index < during), True].mean())
    sd = float(sh.loc[sh.index >= during, True].mean())
    shoppers = {"per_week_before": round(sb), "per_week_during": round(sd), "pct_change": round((sd / sb - 1) * 100, 1) if sb else None,
                "units_per_shopper_before": round(region["before"] / sb, 2) if sb else None,
                "units_per_shopper_during": round(region["during"] / sd, 2) if sd else None}
    rows = []
    for sid, g in by_store.groupby("store_id"):
        b = g.loc[~g["period"], "units"].sum() / BASE_WEEKS
        d = g.loc[g["period"], "units"].sum() / WINDOW_WEEKS
        rows.append({"store_id": sid, "store": lab.city(sid), "per_week_before": round(float(b), 1),
                     "per_week_during": round(float(d), 1), "pct_change": round(float((d / b - 1) * 100), 1) if b else None})
    rows.sort(key=lambda r: (r["pct_change"] is None, r["pct_change"]))

    def index(col):          # the 4 weeks before the window = 100
        base = wk.loc[(wk.index >= before) & (wk.index < during), col].mean()
        return [round(float(v / base * 100), 1) for v in wk[col]]

    series = [{"name": label, "values": index(True)}]
    if rest:
        series.append({"name": "Rest of chain", "values": index(False)})
    gap = round(region["pct"] - rest["pct"], 1) if rest and region["pct"] is not None and rest["pct"] is not None else None
    finding = (f"{cat['label'].capitalize()} in {label}: {region['pct']:+.1f}% in the last {WINDOW_WEEKS} weeks against the "
               f"{BASE_WEEKS} before" + (f"; rest of chain {rest['pct']:+.1f}%." if rest else "."))
    return {"finding": finding,
            "llm": {"category": cat["label"], "certified_definition": cat["certified"], "region": label,
                    "window": [_iso(during), _iso(last + pd.Timedelta(days=6))],
                    "units_per_week_before": region["before"], "units_per_week_during": region["during"],
                    "pct_change": region["pct"], "rest_of_chain_pct_change": rest["pct"] if rest else None,
                    "difference_vs_rest_of_chain_pts": gap, "shoppers": shoppers, "by_store": rows},
            "view": {"kind": "series", "weeks": [_iso(w) for w in wk.index], "series": series,
                     "window": [_iso(during), _iso(last)], "stores": rows, "certified": cat["certified"], "shoppers": shoppers,
                     "note": f"units per week; the {BASE_WEEKS} weeks before the window = 100"}}


# ------------------------------------------------------------------ Nemotron Embed -> cuVS -> Nemotron Rerank
def search_documents(lab, query: str):
    r, akf, timing = lab.retriever, lab.akf, None
    if hasattr(r, "index"):                    # the three stages one by one, so each can be timed
        t0 = time.time()
        q = akf.embed([query], input_type="query")                                    # Nemotron Embed (model call)
        t1 = time.time()
        _, nbrs = akf.search_index(r.index, q, k=min(20, len(r.chunks)))              # cuVS on the GPU
        t2 = time.time()
        cands = r.chunks.iloc[nbrs[0]].reset_index(drop=True)
        best = akf.rerank(query, cands["text"].tolist(), top_n=4)                     # Nemotron Rerank (model call)
        timing = {"model": (t1 - t0) + (time.time() - t2), "gpu": t2 - t1}
        hits = [{"source": cands.loc[i, "source"], "page": int(cands.loc[i, "page"]), "text": cands.loc[i, "text"],
                 "score": round(float(score), 3)} for i, score in best]
    else:
        hits = r.search(query, top_n=4)
    indexed = int(len(r.chunks)) if hasattr(r, "chunks") else None
    extra = {"indexed": indexed, "search_ms": round(timing["gpu"] * 1000, 1) if timing else None}
    if not hits:
        return {"finding": "No matching passages.", "llm": {"query": query, "passages": []},
                "view": {"kind": "evidence", "hits": [], **extra}, "timing": timing}
    return {"finding": f"{len(hits)} passages found. Best match: {hits[0]['source']} p.{hits[0]['page']}.",
            "llm": {"query": query, "passages": [{**h, "text": h["text"][:900]} for h in hits]},
            "view": {"kind": "evidence", "hits": [{"source": h["source"], "page": int(h["page"]),
                                                  "text": " ".join(h["text"].split())[:260]} for h in hits], **extra},
            "timing": timing}


def _host(x):
    """GPU array -> numpy; numpy passes through."""
    return x.get() if hasattr(x, "get") else np.asarray(x)


def _ml(lab):
    """k-means and the silhouette score: cuML on the GPU, scikit-learn on the CPU. Same calls either way."""
    if lab.engine == "gpu":
        from cuml.cluster import KMeans
        from cuml.metrics.cluster import silhouette_score
    else:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
    return KMeans, silhouette_score


def _shopper_groups(lab, cat, ids, before, during, k=6):
    """Group every regular shopper by what they buy (k-means on their category mix), then see which groups cut back."""
    KMeans, _ = _ml(lab)
    xp, s, G = lab.xp, lab.sales, len(lab.groups)
    h = s[(s["week"] >= before - pd.Timedelta(weeks=26)) & (s["week"] < before)]       # the half year before the comparison
    n = int(s["customer_idx"].max()) + 1
    mix = xp.bincount(h["customer_idx"].values.astype("int64") * G + h["node"].values, minlength=n * G).reshape(n, G)
    regular = xp.nonzero(mix.sum(axis=1) >= 3)[0]                                        # at least 3 purchases
    if len(regular) < 50 * k:
        return None
    X = mix[regular].astype("float32")
    X = X / X.sum(axis=1, keepdims=True)                                                 # each shopper's mix adds up to 1
    labels = xp.asarray(KMeans(n_clusters=k, random_state=0, n_init=3).fit_predict(X)).astype("int32")
    group = xp.full(n, k, dtype="int32")                                                 # k = shoppers with little history
    group[regular] = labels
    r = s[s[cat["column"]].isin(cat["values"]) & (s["week"] >= before)]
    code = (group[r["customer_idx"].values] * 4 + r["store_id"].isin(ids).values.astype("int32") * 2
            + (r["week"] >= during).values.astype("int32"))
    units = _host(xp.bincount(code, minlength=(k + 1) * 4)).reshape(k + 1, 2, 2)         # group x in region x during
    sizes = _host(xp.bincount(labels, minlength=k))
    rows = []
    for j in range(k + 1):
        if j < k:
            top = np.argsort(-_host(X[labels == j].mean(axis=0)))[:2] if sizes[j] else []
            name = "Mostly " + " and ".join(lab.groups[int(i)] for i in top)
        else:
            name = "New or occasional shoppers"
        rb, rd = units[j, 1, 0] / BASE_WEEKS, units[j, 1, 1] / WINDOW_WEEKS              # in the region: before, during
        ob, od = units[j, 0, 0] / BASE_WEEKS, units[j, 0, 1] / WINDOW_WEEKS              # in the other stores
        lost = rb * (od / ob if ob else 1) - rd                                          # what the other stores imply, minus actual
        rows.append({"group": name, "shoppers": int(sizes[j]) if j < k else None,
                     "region_pct_change": round(float((rd / rb - 1) * 100), 1) if rb else None,
                     "other_stores_pct_change": round(float((od / ob - 1) * 100), 1) if ob else None,
                     "units_lost_per_week": round(float(lost))})
    total = sum(max(x["units_lost_per_week"], 0) for x in rows)
    for x in rows:
        x["share_of_shortfall_pct"] = round(max(x["units_lost_per_week"], 0) / total * 100) if total > 0 else None
    rows.sort(key=lambda x: -x["units_lost_per_week"])
    return {"shoppers_grouped": int(len(regular)), "total_lost_per_week": total, "groups": rows}


# ------------------------------------------------------------------ cuML: which stores and shoppers, cuDF: which products
def explain_drivers(lab, category: str, state: str | None = None):
    KMeans, silhouette_score = _ml(lab)

    cat = lab.category(category)
    before, during, last = _windows(lab)
    s = lab.sales
    s = s[s[cat["column"]].isin(cat["values"]) & (s["week"] > last - pd.Timedelta(weeks=11)) & (s["week"] <= last)]
    prof = to_pd(s.groupby(["store_id", "week"]).size().reset_index(name="units")).pivot(
        index="store_id", columns="week", values="units").fillna(0).sort_index()
    prof = prof[prof.iloc[:, :4].mean(axis=1) > 0]
    if len(prof) < 4:
        raise ValueError(f"Too few stores sell {cat['label']} to compare them.")
    X = prof.to_numpy(dtype="float32")
    X = X / X[:, :4].mean(axis=1, keepdims=True) * 100          # each store: its first 4 weeks = 100
    X_rel = X / np.median(X, axis=0, keepdims=True) * 100       # each week: the typical store = 100

    silhouette = {}
    for k in range(2, min(5, len(X_rel) - 1) + 1):
        labels_k = _host(KMeans(n_clusters=k, random_state=0, n_init=10).fit_predict(X_rel))
        if len(set(labels_k.tolist())) > 1:
            silhouette[k] = round(float(silhouette_score(X_rel, labels_k)), 3)
    k = max(silhouette, key=silhouette.get)
    labels = _host(KMeans(n_clusters=k, random_state=0, n_init=10).fit_predict(X_rel))
    table = pd.DataFrame({"store_id": prof.index, "cluster": labels.astype(int),
                          "vs_typical_store": X_rel[:, -WINDOW_WEEKS:].mean(axis=1).round(1)}).merge(
        lab.stores_pd[["store_id", "store_name", "state"]], on="store_id")
    by_cluster = table.groupby("cluster")["vs_typical_store"].mean()
    worst = by_cluster.idxmin()
    stands_out = by_cluster[worst] < 85 and (table["cluster"] == worst).sum() < len(table)
    table["affected"] = (table["cluster"] == worst) & bool(stands_out)
    affected = table[table["affected"]]

    ids = affected["store_id"].tolist() or (lab.region(state)[1] if state else [])
    products = []
    if ids:
        r = s[s["store_id"].isin(ids) & (s["week"] >= before)]
        p = to_pd(r.assign(period=r["week"] >= during).groupby(["product_type_name", "period"]).size().reset_index(name="units")).pivot(
            index="product_type_name", columns="period", values="units").reindex(columns=[False, True]).fillna(0)
        p["before"], p["during"] = p[False] / BASE_WEEKS, p[True] / WINDOW_WEEKS
        p["change"] = p["during"] - p["before"]
        products = [{"product_type": name, "per_week_before": round(float(row["before"]), 1),
                     "per_week_during": round(float(row["during"]), 1), "change_per_week": round(float(row["change"]), 1)}
                    for name, row in p.sort_values("change").head(5).iterrows()]

    rows = [{"store_id": r["store_id"], "store": r["store_name"], "state": r["state"], "cluster": int(r["cluster"]),
             "vs_typical_store": float(r["vs_typical_store"]), "affected": bool(r["affected"])}
            for _, r in table.sort_values("vs_typical_store").iterrows()]
    if len(affected):
        finding = (f"The change is concentrated in {len(affected)} of {len(table)} stores: "
                   f"{', '.join(affected.sort_values('vs_typical_store')['store_name'])}, "
                   f"at {by_cluster[worst]:.0f}% of the typical store.")
    else:
        finding = f"No group of stores stands out for {cat['label']}: every store moved with the chain."
    shoppers = _shopper_groups(lab, cat, ids, before, during) if ids else None
    if shoppers and shoppers["total_lost_per_week"] > 0:
        lead = shoppers["groups"][0]
        if lead["share_of_shortfall_pct"] >= 60:
            finding += f" {lead['share_of_shortfall_pct']}% of the shortfall comes from one shopper group: {lead['group'].lower()}."
        else:
            finding += (f" The shortfall is spread across shopper groups (the largest has {lead['share_of_shortfall_pct']}%), "
                        "so it is not one kind of shopper leaving.")
    return {"finding": finding,
            "llm": {"category": cat["label"], "method": "k-means on each store's weekly curve relative to the typical store",
                    "clusters": k, "silhouette_by_k": silhouette, "affected_stores": [r for r in rows if r["affected"]],
                    "unaffected_stores_in_state": [r["store"] for r in rows if state and r["state"] == lab.region(state)[0] and not r["affected"]],
                    "products_that_moved_most": products,
                    "shopper_groups": {**shoppers, "method": "k-means on each shopper's category mix over the 26 weeks before"} if shoppers else None},
            "view": {"kind": "stores", "k": k, "silhouette": silhouette, "stores": rows, "products": products, "shoppers": shoppers}}


def _pagerank(lab, edges):
    """PageRank of a weighted "bought next" graph: cuGraph on the GPU, NetworkX on the CPU -> a score per product."""
    if len(edges) == 0:
        return pd.Series(dtype="float64")
    if lab.engine == "gpu":
        import cugraph
        g = cugraph.Graph(directed=True)
        g.from_cudf_edgelist(edges, source="article_id", destination="next_id", edge_attr="weight", store_transposed=True)
        return to_pd(cugraph.pagerank(g, alpha=0.85)).set_index("vertex")["pagerank"]
    import networkx as nx
    g = nx.from_pandas_edgelist(edges, "article_id", "next_id", edge_attr="weight", create_using=nx.DiGraph)
    return pd.Series(nx.pagerank(g, alpha=0.85, weight="weight"), dtype="float64")


# ------------------------------------------------------------------ cuGraph + cuDF: where demand went
def trace_demand(lab, category: str, state: str | None = None, stores: list | None = None):
    cat = lab.category(category)
    if cat["column"] != "garment_group_name":
        raise ValueError("trace_demand works on garment groups. Use one of: " + ", ".join(lab.groups))
    group = cat["values"][0]
    label, ids = lab.region(state, stores)
    before, during, last = _windows(lab)
    s = lab.sales
    s = s[(s["week"] >= before) & (s["week"] <= last)]
    s = s.assign(in_region=s["store_id"].isin(ids), period=s["week"] >= during)

    # 1) Units against what the other stores imply (difference-in-differences, cuDF)
    u = to_pd(s.groupby(["garment_group_name", "in_region", "period"]).size().reset_index(name="units")).pivot_table(
        index="garment_group_name", columns=["in_region", "period"], values="units", fill_value=0)
    if (False, True) not in u.columns or (True, True) not in u.columns:
        raise ValueError("trace_demand needs stores inside and outside the region to compare.")
    reg_pre, reg_dur = u[(True, False)] / BASE_WEEKS, u[(True, True)] / WINDOW_WEEKS
    ctl_pre, ctl_dur = u[(False, False)] / BASE_WEEKS, u[(False, True)] / WINDOW_WEEKS
    gap = reg_dur - reg_pre * (ctl_dur / ctl_pre)               # actual minus expected, per week
    lost = float(-gap[group])

    # 2) Where shoppers went next: PageRank on the product-to-product graph (cuGraph), then summed by category
    sizes = []

    def flow(t):
        b = t[["customer_idx", "t_dat", "article_id"]].drop_duplicates().sort_values(["customer_idx", "t_dat"])
        b["next_id"] = b.groupby("customer_idx")["article_id"].shift(-1)
        e = b.dropna(subset=["next_id"])
        e = e[e["article_id"] != e["next_id"]]
        e = e.groupby(["article_id", "next_id"]).size().reset_index(name="weight")
        e["next_id"] = e["next_id"].astype(e["article_id"].dtype)
        e["weight"] = e["weight"].astype("float32")
        scores = _pagerank(lab, e)
        sizes.append((int(len(e)), int(len(scores))))
        return scores

    runs = {name: flow(s[(s["in_region"] == r) & (s["period"] == p)])
            for name, r, p in [("reg_pre", True, False), ("reg_dur", True, True),
                               ("ctl_pre", False, False), ("ctl_dur", False, True)]}

    def shift(by, rest_only=False, min_share=0.0):
        """Change in each label's share of shopper flow, against the other stores, in points."""
        cols = {}
        for name, pr in runs.items():
            if rest_only:          # leave the category itself out and look at shares among the rest: its own fall lifts every other share
                pr = pr[lab.article_group.reindex(pr.index).to_numpy() != group]
                pr = pr / pr.sum()
            cols[name] = pr.groupby(by.reindex(pr.index).to_numpy()).sum()
        m = pd.DataFrame(cols)
        m = m[m["reg_pre"] >= min_share]
        x = ((m["reg_dur"] / m["reg_pre"] - 1) - (m["ctl_dur"] / m["ctl_pre"] - 1)) * 100
        return x.replace([np.inf, -np.inf], np.nan).dropna()

    own = shift(lab.article_group).get(group)                       # the category's own share of flow
    excess = shift(lab.article_group, rest_only=True)               # every other category, as shares among themselves
    types = [{"product_type": name, "excess_pts": round(float(v), 1)}
             for name, v in shift(lab.article_type, rest_only=True, min_share=0.01).sort_values(ascending=False).head(5).items() if v >= 3]
    links, products = max(sizes)

    # A destination has to gain both units and shopper flow. The units decide the order.
    to = [{"category": name, "extra_units_per_week": round(float(gap[name])),
           "share_of_lost_pct": round(float(gap[name] / lost * 100), 1) if lost > 0 else None,
           "shopper_flow_change_pts": round(float(pts), 1)}
          for name, pts in excess.drop(group, errors="ignore").items() if pts >= 3 and lost > 0 and gap.get(name, 0) >= 0.10 * lost]
    to = sorted(to, key=lambda x: -x["extra_units_per_week"])[:3]
    flow = [{"category": name, "excess_pts": round(float(v), 1)} for name, v in excess.sort_values().items()]
    losses = ([{"category": group, "excess_pts": round(float(own), 1)}] if own is not None and own < 0 else []) + [x for x in flow if x["excess_pts"] < 0][:2]
    gains = [x for x in reversed(flow) if x["excess_pts"] > 0][:3]
    if lost > 0 and to:
        finding = (f"{label} sold {lost:,.0f} fewer {group} units a week than the other stores imply. "
                   f"About {to[0]['share_of_lost_pct']:.0f}% of that shows up as extra {to[0]['category']} sales.")
    elif lost > 0:
        finding = f"{label} sold {lost:,.0f} fewer {group} units a week than the other stores imply, with no clear substitute."
    else:
        finding = f"No shortfall for {group} in {label} against the other stores."
    return {"finding": finding,
            "llm": {"category": group, "region": label, "units_lost_per_week_vs_other_stores": round(lost),
                    "demand_went_to": to, "note": "The first destination is the strongest signal; smaller shares may be noise. Flow changes for the other "
                            "categories are shares among themselves, so the lost category's own fall does not lift them all.",
                    "shopper_flow_shift_pts": {"largest_losses": losses, "largest_gains": gains},
                    "product_types_that_gained_flow": types, "graph": {"products": products, "links": links}},
            "view": {"kind": "flows", "category": group, "region": label, "lost": round(lost), "to": to,
                     "losses": losses, "gains": gains, "types": types, "graph": {"products": products, "links": links}}}


# ------------------------------------------------------------------ Kumo-Forecast
SEQ_LEN = 512          # Kumo-Forecast reads a fixed window of 512 time steps
_RUNNER = '''"""Run NVIDIA Kumo-Forecast once per series. Usage: python kumo_runner.py IN.csv OUT.csv HORIZON SEQ_LEN"""
import os
import sys

sys.path.insert(0, os.getcwd())
import pandas as pd
from sdk.forecasting import ForecastingConfig, perform_forecasting

src, dst, horizon, seq_len = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
wide = pd.read_csv(src, parse_dates=["timestamp"])
out = {}
for col in [c for c in wide.columns if c != "timestamp"]:
    cfg = ForecastingConfig(timestamp_column="timestamp", target_column=col, seq_len=seq_len, forecast_horizon=horizon)
    res = perform_forecasting(df=wide[["timestamp", col]].copy(), config=cfg)
    name = f"{col}_forecast"
    out[col] = res[name if name in res.columns else res.columns[-1]].to_numpy()[:horizon]
pd.DataFrame(out).to_csv(dst, index=False)
'''


def _kumo(lab, hist, horizon):
    """Zero-shot forecast for every column of `hist` (one row per day), through Kumo-Forecast's own environment."""
    kumo_dir = Path(os.getenv("KUMO_FORECAST_DIR", Path.home() / "Kumo-TS" / "Kumo-Forecast")).expanduser()
    venv = kumo_dir / ".venv" / "bin" / "python"
    if venv.exists():
        python, cwd = str(venv), kumo_dir
    elif (lab.akf.ART / "sdk" / "forecasting.py").exists() or os.getenv("KUMO_IN_THIS_ENV"):
        python, cwd = sys.executable, lab.akf.ART
    else:
        raise RuntimeError(f"Kumo-Forecast was not found at {kumo_dir}. Set KUMO_FORECAST_DIR (see notebook 05). "
                           "Without it only the saved outerwear forecast from notebook 05 is available.")
    missing = max(0, SEQ_LEN - len(hist))
    if missing:          # shorter than the model's window: backfill the start with the same weekdays a year later
        pad = pd.date_range(end=hist.index[0] - pd.Timedelta(days=1), periods=missing, freq="D")
        donor = hist.reindex(pad + pd.Timedelta(days=364))
        donor.index = pad
        model_input = pd.concat([donor.fillna(hist.mean()), hist])
    else:
        model_input = hist.tail(SEQ_LEN)
    runner, src, dst = lab.akf.ART / "kumo_runner.py", lab.akf.ART / "kumo_app_input.csv", lab.akf.ART / "kumo_app_output.csv"
    runner.write_text(_RUNNER)
    model_input.rename_axis("timestamp").reset_index().to_csv(src, index=False)
    dst.unlink(missing_ok=True)
    done = subprocess.run([python, str(runner), str(src), str(dst), str(horizon), str(SEQ_LEN)],
                          cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError("Kumo-Forecast failed: " + (done.stderr or done.stdout)[-400:])
    out = pd.read_csv(dst)[list(hist.columns)].clip(lower=0)
    out.index = pd.date_range(hist.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    return out


def forecast_demand(lab, category: str = "outerwear", state: str | None = None, stores: list | None = None, weeks: int = 4):
    cat = lab.category(category)
    label, ids = lab.region(state, stores) if (state or stores) else ("All stores", lab.stores_pd["store_id"].tolist())
    weeks = int(max(1, min(8, weeks)))
    s = lab.sales
    s = s[s[cat["column"]].isin(cat["values"]) & s["store_id"].isin(ids)]
    daily = to_pd(s.groupby(["t_dat", "store_id"]).size().reset_index(name="units")).pivot(
        index="t_dat", columns="store_id", values="units")
    daily = daily.reindex(pd.date_range(daily.index.min(), lab.today, freq="D")).fillna(0.0).astype("float32")

    saved, accuracy, model_seconds = lab.akf.ART / "forecast_daily.parquet", None, 0.0
    if cat["certified"] and saved.exists() and weeks <= 4:
        f = pd.read_parquet(saved)
        fc = f[f["series"] == "forecast"].set_index("date")[list(daily.columns)].iloc[:weeks * 7] * lab.scale
        source = "saved by notebook 05"
        if (lab.akf.ART / "level5_forecast.json").exists():
            j = lab.akf.load_json("level5_forecast.json")
            accuracy = {"kumo_wape_pct": j.get("wape_pct"), "naive_wape_pct": j.get("naive_wape_pct")}
    else:
        t0 = time.time()
        fc, source = _kumo(lab, daily, weeks * 7), "Kumo-Forecast, run now"
        model_seconds = time.time() - t0

    hist_w = daily.sum(axis=1).to_numpy()[-70:].reshape(-1, 7).sum(axis=1)
    fc_w = fc.sum(axis=1).to_numpy().reshape(-1, 7).sum(axis=1)
    starts = [lab.today - pd.Timedelta(days=69 - 7 * i) for i in range(len(hist_w) + len(fc_w))]
    recent = daily.tail(WINDOW_WEEKS * 7).sum() / WINDOW_WEEKS
    ahead = fc.iloc[:14].sum() / (min(14, len(fc)) / 7)
    rows = [{"store_id": sid, "store": lab.city(sid), "per_week_last_3_weeks": round(float(recent[sid])),
             "per_week_next_2_weeks": round(float(ahead[sid])),
             "change_pct": round(float((ahead[sid] / recent[sid] - 1) * 100)) if recent[sid] else None} for sid in daily.columns]
    total_recent, total_ahead = float(recent.sum()), float(ahead.sum())
    change = (total_ahead / total_recent - 1) * 100 if total_recent else 0.0
    finding = (f"{cat['label'].capitalize()} in {label}: about {total_ahead:,.0f} units a week over the next two weeks, "
               f"{change:+.0f}% against the last {WINDOW_WEEKS} weeks.")
    return {"finding": finding,
            "llm": {"category": cat["label"], "region": label, "model": "NVIDIA Kumo-Forecast (zero-shot)", "source": source,
                    "units_per_week_last_3_weeks": round(total_recent), "units_per_week_next_2_weeks": round(total_ahead),
                    "change_pct": round(change), "weekly_forecast": [round(float(v)) for v in fc_w], "accuracy": accuracy, "by_store": rows},
            "view": {"kind": "forecast", "weeks": [_iso(d) for d in starts],
                     "history": [round(float(v)) for v in hist_w], "forecast": [round(float(v)) for v in fc_w],
                     "stores": rows, "source": source, "accuracy": accuracy},
            "timing": {"model": model_seconds}}


# ------------------------------------------------------------------ cuOpt: the transfer plan, re-solved on demand
def plan_transfers(lab, category: str = "outerwear", max_units_out_per_store: int | None = None):
    cat = lab.category(category)
    if not (cat["certified"] and (lab.akf.ART / "level6_inputs.json").exists()):
        raise ValueError("The lab has inventory and transfer-policy data for outerwear only (written by notebook 06).")
    inp = lab.akf.load_json("level6_inputs.json")
    policy_cap = int(inp["max_units_out_per_store_per_week"])
    cap = int(max_units_out_per_store or policy_cap)
    lane = {(x["from"], x["to"]): x for x in inp["lanes"]}
    res = lab.akf.solve_transfer_plan({s: min(int(a), cap) for s, a in inp["available"].items()},
                                      {s: int(n) for s, n in inp["need"].items()},
                                      {k: float(v["profit_per_unit"]) for k, v in lane.items()})
    rows = [{"from": lab.city(a), "to": lab.city(b), "from_id": a, "to_id": b, "units": int(round(u)),
             "miles": round(float(lane[(a, b)]["miles"])), "cost_usd": round(float(u * lane[(a, b)]["cost_per_unit"]))}
            for (a, b), u in sorted(res["flows"].items())]
    units = sum(r["units"] for r in rows)
    what_if = cap != policy_cap
    finding = (f"Move {units:,} units on {len(rows)} lanes for a net margin gain of ${res['objective']:,.0f}"
               + (f", with a cap of {cap:,} units per store (the policy says {policy_cap:,})." if what_if else "."))
    return {"finding": finding,
            "llm": {"status": res["status"], "cap_per_store": cap, "policy_cap_per_store": policy_cap, "what_if": what_if,
                    "units_moved": units, "net_margin_gain_usd": round(res["objective"]),
                    "recovered_sales_usd": round(units * float(inp["avg_price"])),
                    "transfer_cost_usd": sum(r["cost_usd"] for r in rows), "solve_seconds": round(res["solve_time"], 3), "plan": rows},
            "view": {"kind": "plan", "rows": rows, "units": units, "net_margin_gain_usd": round(res["objective"]),
                     "cap": cap, "policy_cap": policy_cap, "what_if": what_if, "status": res["status"],
                     "solve_seconds": round(res["solve_time"], 3)}}


# ------------------------------------------------------------------ what the agent sees
_CATEGORY = {"type": "string", "description": "A certified business term (outerwear) or a garment group name (Knitwear, Dresses Ladies, ...)."}
_STATE = {"type": "string", "description": "US state code or name, for example TX."}
_STORES = {"type": "array", "items": {"type": "string"}, "description": "Store ids (TX-HOU-01) or city names (Houston)."}

TOOLS = [
    {"name": "define_term", "rail": "terms", "title": "Define terms", "lib": "Auto-Ontology", "fn": define_term, "gpu": False,
     "description": "The certified definition of a business term such as 'outerwear': the column rule, synonyms and source.",
     "params": {"term": {"type": "string"}}, "required": ["term"]},
    {"name": "scan_anomalies", "rail": "scan", "title": "Scan sales", "lib": "cuDF", "fn": scan_anomalies,
     "description": "Scan every state and garment group for unusual moves in the last six weeks, using the whole sales history. For "
                    "each flagged series it also gives the change against the same weeks last year and in shoppers. Use it first "
                    "when the question does not say where or when the problem is.", "params": {}, "required": []},
    {"name": "measure_sales", "rail": "scan", "title": "Scan sales", "lib": "cuDF", "fn": measure_sales,
     "description": "Weekly units for one category in one state or set of stores, the last 3 weeks against the 4 before, "
                    "compared with the rest of the chain and broken down by store.",
     "params": {"category": _CATEGORY, "state": _STATE, "stores": _STORES}, "required": ["category"]},
    {"name": "search_documents", "rail": "docs", "title": "Search documents", "lib": "Nemotron + cuVS", "fn": search_documents,
     "description": "Search promo calendars, supplier contracts and store policies. Returns passages to cite as [file p.N].",
     "params": {"query": {"type": "string"}}, "required": ["query"]},
    {"name": "explain_drivers", "rail": "drivers", "title": "Explain drivers", "lib": "cuDF + cuML", "fn": explain_drivers,
     "description": "Which stores drive a category's change (clustering of store sales curves), which product types moved most, and "
                    "which groups of shoppers cut back (clustering of every regular shopper by what they buy).",
     "params": {"category": _CATEGORY, "state": _STATE}, "required": ["category"]},
    {"name": "trace_demand", "rail": "graph", "title": "Trace demand", "lib": "cuDF + cuGraph", "fn": trace_demand,
     "description": "Where lost demand for a garment group went: units lost against other stores, and which categories and product "
                    "types gained shopper flow on the graph of what shoppers buy next. Needs a state or a list of stores.",
     "params": {"category": _CATEGORY, "state": _STATE, "stores": _STORES}, "required": ["category"]},
    {"name": "forecast_demand", "rail": "fcst", "title": "Forecast", "lib": "Kumo", "fn": forecast_demand,
     "description": "Zero-shot forecast of weekly units for a category, for all stores or a state or set of stores.",
     "params": {"category": _CATEGORY, "state": _STATE, "stores": _STORES,
                "weeks": {"type": "integer", "description": "Weeks ahead, 1 to 8. Default 4."}}, "required": []},
    {"name": "plan_transfers", "rail": "plan", "title": "Plan", "lib": "cuOpt", "fn": plan_transfers,
     "description": "The best inter-store outerwear transfers under the transfer policy. Pass max_units_out_per_store to test a "
                    "different weekly shipping cap; the plan is solved again on the spot.",
     "params": {"category": _CATEGORY, "max_units_out_per_store": {"type": "integer"}}, "required": []},
]
BY_NAME = {t["name"]: t for t in TOOLS}
# "cpu" names the CPU library a step is timed against. "why" says why a step has no CPU comparison.
RAIL = [{"key": "terms", "title": "Define terms", "lib": "Auto-Ontology", "why": "a lookup of the certified term, no GPU step"},
        {"key": "scan", "title": "Scan sales", "lib": "cuDF", "cpu": "pandas"},
        {"key": "docs", "title": "Search documents", "lib": "Nemotron + cuVS", "why": "the passage index is too small for the GPU to matter"},
        {"key": "drivers", "title": "Explain drivers", "lib": "cuDF + cuML", "cpu": "pandas + scikit-learn"},
        {"key": "graph", "title": "Trace demand", "lib": "cuDF + cuGraph", "cpu": "pandas + NetworkX"},
        {"key": "fcst", "title": "Forecast", "lib": "Kumo", "why": "the forecast comes from a model; only its data preparation is timed here"},
        {"key": "plan", "title": "Plan", "lib": "cuOpt", "why": "a small problem, solved in a fraction of a second"},
        {"key": "answer", "title": "Write answer", "lib": "Nemotron LLM"}]


def schemas():
    """The tools in OpenAI function-calling format."""
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
             "parameters": {"type": "object", "properties": t["params"], "required": t["required"]}}} for t in TOOLS]

# ==================================================================================================
# 3. The agent loop. run() yields plain dicts: tool_start, tool_result, answer, error
# ==================================================================================================

SYSTEM = """You are a retail merchandising analyst for a US apparel chain with 14 stores in 8 states. "Today" is {today}.
You work by calling tools. Never invent figures: every number in your answer must come from a tool result, and documents are cited as [file p.N].
Tools take a category (a certified business term such as outerwear, or a garment group name) and a region (a state code, or a list of stores).
For a broad request, call scan_anomalies first, then investigate the largest flagged series with measure_sales, explain_drivers, search_documents, trace_demand, forecast_demand and plan_transfers, as far as each applies.
For a question about one thing (a definition, a document, a forecast, where demand went, who is affected), call the one tool that answers it.
If the question changes a rule, for example the weekly shipping cap, call plan_transfers with the new value.
If a tool returns an error, read it, then correct the call or say what is missing. Stop calling tools once you can answer.
Answer concisely in Markdown. For an investigation use these headings: **What happened**, **Why**, **Where the demand went**, **What happens next**, **Recommended actions**. For a narrow question, answer it directly.
If a category has no certified definition, say that its figures are provisional."""

_NUMBER = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)([KkMm])?(?![\w])")
_SCALE = {"": 1, "k": 1e3, "m": 1e6}


def _numbers(text: str) -> dict:
    """{value: tolerance} for each number in the text. The tolerance is half a unit of the last digit shown."""
    found = {}
    for n, suffix in _NUMBER.findall(text):
        scale = _SCALE[suffix.lower()]
        decimals = len(n.split(".")[1]) if "." in n else 0
        found[float(n.replace(",", "")) * scale] = 0.5 * 10 ** -decimals * scale
    return found


def check_grounding(answer: str, results: list) -> dict:
    """Which numbers in the answer also appear in a tool result? A quick screen, not a proof."""
    evidence = _numbers(json.dumps(results, default=str))
    in_answer = {n: tol for n, tol in _numbers(answer).items() if n > 12}
    unsupported = sorted(n for n, tol in in_answer.items() if not any(abs(n - e) <= max(tol, 0.01 * e) for e in evidence))
    return {"numbers_checked": len(in_answer), "supported": len(in_answer) - len(unsupported), "unsupported": unsupported}


def run(lab, question: str, max_turns: int = 14, cpu_times: dict | None = None):
    cpu_times = cpu_times or {}
    started = time.time()
    messages = [{"role": "system", "content": SYSTEM.format(today=lab.today.strftime("%B %d, %Y"))},
                {"role": "user", "content": question}]
    results, llm_seconds, tool_seconds, n = [], 0.0, 0.0, 0
    for _ in range(max_turns):
        t0 = time.time()
        try:
            reply = lab.akf.chat(messages, tools=schemas(), temperature=0.2)
        except Exception as e:
            yield {"type": "error", "message": f"The language model call failed: {type(e).__name__}: {e}"}
            return
        llm_seconds += time.time() - t0
        messages.append(reply.model_dump(exclude_none=True))
        if not reply.tool_calls:
            text = reply.content or ""
            yield {"type": "answer", "text": text, "grounding": check_grounding(text, results),
                   "llm_seconds": round(llm_seconds, 2), "tool_seconds": round(tool_seconds, 2),
                   "seconds": round(time.time() - started, 2)}
            return
        for call in reply.tool_calls:
            n += 1
            name = call.function.name
            spec = BY_NAME.get(name)
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            yield {"type": "tool_start", "id": n, "tool": name, "rail": spec["rail"] if spec else "answer",
                   "title": spec["title"] if spec else name, "lib": spec["lib"] if spec else "", "args": args}
            t0 = time.time()
            try:
                if spec is None:
                    raise ValueError(f"Unknown tool '{name}'. Available: {', '.join(BY_NAME)}")
                out = spec["fn"](lab, **args)
                ok, for_model, finding, view, timing = True, out["llm"], out["finding"], out["view"], out.get("timing") or {}
            except Exception as e:                      # hand the error to the model so it can correct the call
                ok, finding, timing = False, f"{type(e).__name__}: {e}", {}
                for_model, view = {"error": finding}, {"kind": "error", "message": finding}
            seconds = time.time() - t0
            model = min(seconds, timing.get("model", 0.0))
            gpu = timing.get("gpu", seconds - model) if ok and spec.get("gpu", True) else 0.0
            tool_seconds += seconds
            results.append(for_model)
            yield {"type": "tool_result", "id": n, "tool": name, "rail": spec["rail"] if spec else "answer", "ok": ok,
                   "seconds": round(seconds, 2), "gpu_seconds": round(gpu, 3), "model_seconds": round(model, 2),
                   "cpu_seconds": cpu_times.get(name) if ok else None, "finding": finding, "view": view}
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(for_model, default=str)[:8000]})
    yield {"type": "answer", "text": "I stopped after too many tool calls without reaching an answer.",
           "grounding": check_grounding("", results), "llm_seconds": round(llm_seconds, 2),
           "tool_seconds": round(tool_seconds, 2), "seconds": round(time.time() - started, 2)}

# ==================================================================================================
# 4. The web server:  GET /  the screen   GET /api/info  what is loaded   POST /api/ask  events for one question
# ==================================================================================================

# Each example is aimed at one library. The model still chooses the tools, so it may call others too.
SUGGESTIONS = [{"q": "Why did outerwear sales drop in Texas, and what should we do?", "libs": "all tools"},
               {"q": "Scan every category and region for anything unusual.", "libs": "cuDF"},
               {"q": "Which stores and which shoppers are behind the Texas outerwear drop?", "libs": "cuML"},
               {"q": "Where did the lost outerwear demand in Houston and Dallas go?", "libs": "cuGraph"},
               {"q": "What do the supplier contract and promo calendar say about outerwear in November?", "libs": "Nemotron + cuVS"},
               {"q": "Forecast outerwear for Houston and Dallas for the next four weeks.", "libs": "Kumo"},
               {"q": "What if each store could ship 1,200 units a week?", "libs": "cuOpt"},
               {"q": "What does cold-weather apparel mean in our data?", "libs": "Auto-Ontology"}]


def make_handler(lab, cpu_times: dict):
    busy = threading.Lock()                     # one question at a time: the GPU is shared

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):      # keep the console for the agent's own lines
            pass

        def _send(self, status, body: bytes, content_type: str):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                info = {"version": __version__, "today": lab.today.strftime("%B %d, %Y"), "rows": lab.rows,
                        "stores": int(len(lab.stores_pd)), "states": sorted(set(lab.stores_pd["state"])),
                        "categories": len(lab.groups), "engine": lab.engine, "scale": lab.scale, "load_seconds": lab.load_seconds, "rail": RAIL,
                        "suggestions": SUGGESTIONS, "cpu_times": cpu_times}
                self._send(200, json.dumps(info).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/ask":
                return self._send(404, b"not found", "text/plain")
            try:
                length = int(self.headers.get("Content-Length") or 0)
                question = str(json.loads(self.rfile.read(length) or b"{}").get("question", "")).strip()
            except (ValueError, json.JSONDecodeError):
                question = ""
            if not question:
                return self._send(400, b'{"error": "send {\\"question\\": \\"...\\"}"}', "application/json")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            def emit(event):
                self.wfile.write(b"data: " + json.dumps(event, default=str).encode() + b"\n\n")
                self.wfile.flush()

            if not busy.acquire(blocking=False):
                emit({"type": "error", "message": "The agent is answering another question. Try again in a moment."})
                return
            try:
                print(f"\n? {question}")
                for event in run(lab, question, cpu_times=cpu_times):
                    if event["type"] == "tool_result":
                        print(f"  {event['tool']:18s} {event['seconds']:6.2f}s  {event['finding'][:110]}")
                    emit(event)
            except (BrokenPipeError, ConnectionResetError):
                pass                                    # the browser went away
            except Exception as e:
                emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
            finally:
                busy.release()

    return Handler


def serve(lab, host: str = "127.0.0.1", port: int = 8050, cpu_times: dict | None = None):
    httpd = ThreadingHTTPServer((host, port), make_handler(lab, cpu_times or {}))
    print(f"Merchandising agent ready on http://{host}:{port}  ({lab.rows:,} sales rows up to {lab.today:%b %d, %Y}"
          + (f", data copied {lab.scale}x" if lab.scale > 1 else "") + ")")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()

# ==================================================================================================
# 5. Start
# ==================================================================================================

def cpu_file(lab):
    """Where the CPU times for this data size are kept: one file per --scale."""
    return lab.akf.ART / ("app_cpu_times.json" if lab.scale == 1 else f"app_cpu_times_x{lab.scale}.json")


def record_cpu(lab_dir: str, scale: int = 1):
    """Time the data steps on the CPU (pandas, scikit-learn, NetworkX) and save the seconds for the screen to show."""
    print("Loading the lab with pandas (this takes a while and several GB of memory)...")
    lab = Lab(lab_dir, engine="cpu", scale=scale)
    times = {"load": lab.load_seconds}
    print(f"  load and join: {times['load']}s on CPU")
    for name, call in [("scan_anomalies", lambda: scan_anomalies(lab)),
                       ("measure_sales", lambda: measure_sales(lab, "outerwear", state="TX")),
                       ("explain_drivers", lambda: explain_drivers(lab, "outerwear", state="TX")),
                       ("trace_demand", lambda: trace_demand(lab, "outerwear", state="TX"))]:
        t0 = time.time()
        try:
            call()
        except ImportError as e:            # scikit-learn, or NetworkX with SciPy, is not installed
            print(f"  {name}: skipped ({e}). Install scikit-learn, networkx and scipy to time this step.")
            continue
        times[name] = round(time.time() - t0, 2)
        print(f"  {name}: {times[name]}s on CPU")
    cpu_file(lab).write_text(json.dumps(times, indent=2))
    print(f"Saved to artifacts/{cpu_file(lab).name}")


PREPARE = [("00", ["transactions.parquet", "articles.parquet", "stores.parquet", "customers.parquet", "inventory.parquet"]),
           ("01", ["level1_naive_change.json"]),
           ("02", ["outerwear_definition.json"]),
           ("03", ["doc_chunks.parquet", "doc_embeddings.npy"]),
           ("04", ["level4_demand_shift.json"]),
           ("05", ["forecast_daily.parquet", "forecast_weekly.parquet", "level5_forecast.json"]),
           ("06", ["level6_inputs.json"])]


PREPARE_KEYS = '''# Added by --prepare: the "paste your key" prompts read the environment instead
import getpass as _getpass
import os as _os


def _key_from_environment(prompt="", *args, **kwargs):
    text = str(prompt).lower()
    for word, name in (("kaggle", "KAGGLE_API_TOKEN"), ("ontology", "AUTO_ONTOLOGY_API_TOKEN"), ("nvidia", "NVIDIA_API_KEY")):
        if word in text:
            return _os.environ.get(name, "")
    return ""


_getpass.getpass = _key_from_environment
try:        # Jupyter puts its own prompt back before every cell, so the kernel needs the same answer
    get_ipython().kernel.getpass = _key_from_environment
except Exception:
    pass
'''


def _installed(module):
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _cell_errors(path):
    """[(cell number, error)] for every cell that failed in an executed notebook."""
    try:
        cells = json.loads(Path(path).read_text())["cells"]
    except (OSError, ValueError, KeyError):
        return []
    return [(i, f"{o.get('ename')}: {str(o.get('evalue'))[:200]}")          # i counts from 1 in the original: cell 0 is the added one
            for i, c in enumerate(cells) for o in c.get("outputs", []) if o.get("output_type") == "error"]


def prepare(parser, lab_dir):
    """Run the lab's notebooks 00 to 06 in order, starting at the first one whose results are missing."""
    lab_dir = Path(lab_dir).expanduser().resolve()
    art = lab_dir / "artifacts"
    books = []
    for prefix, files in PREPARE:
        found = sorted(lab_dir.glob(prefix + "_*.ipynb"))
        if not found:
            parser.error(f"There is no notebook {prefix}_*.ipynb in {lab_dir}. Point --lab at the lab folder.")
        books.append((found[0], files))
    first = next((i for i, (_, files) in enumerate(books) if not all((art / f).exists() for f in files)), None)
    if first is None:
        print("Prepare: the results of notebooks 00 to 06 are already there. Nothing to run.")
        return
    todo = books[first:]                      # a notebook reads what the earlier ones saved, so everything after it runs again

    problems = []
    if not os.getenv("NVIDIA_API_KEY"):
        problems.append("NVIDIA_API_KEY is not set. Get a key at https://build.nvidia.com and export it.")
    if first == 0 and not os.getenv("KAGGLE_API_TOKEN"):
        problems.append("KAGGLE_API_TOKEN is not set. Notebook 00 downloads the H&M data from Kaggle with it.")
    if first <= 5:                            # notebook 05 will run, and it needs Kumo-Forecast
        kumo = Path(os.getenv("KUMO_FORECAST_DIR", Path.home() / "Kumo-TS" / "Kumo-Forecast")).expanduser()
        if not (kumo / ".venv" / "bin" / "python").exists() and not _installed("sdk.forecasting"):
            problems.append(f"Kumo-Forecast was not found at {kumo}. Do the one-time setup at the top of notebook 05, or set KUMO_FORECAST_DIR.")
    for module in ("nbconvert", "ipykernel"):
        if not _installed(module):
            problems.append(f"{module} is not installed in this environment (pip install nbconvert ipykernel).")
    if problems:
        parser.error("--prepare cannot start:\n  - " + "\n  - ".join(problems))
    if first <= 2 and not os.getenv("AUTO_ONTOLOGY_API_TOKEN"):
        print("Note: AUTO_ONTOLOGY_API_TOKEN is not set, so notebook 02 applies the contract rule with DuckDB instead of Auto-Ontology.")

    # Run each notebook with this Python, whatever kernel name the notebook file carries
    runs = art / "prepare_runs"
    spec = runs / "kernels" / "akf-prepare"
    spec.mkdir(parents=True, exist_ok=True)
    (spec / "kernel.json").write_text(json.dumps({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                                                  "display_name": "akf-prepare", "language": "python"}))
    env = dict(os.environ, JUPYTER_PATH=os.pathsep.join(filter(None, [str(runs), os.environ.get("JUPYTER_PATH")])))
    print(f"Prepare: running {len(todo)} notebook(s), from {todo[0][0].name}. This takes a long time; each one prints a line when it is done.")
    started = time.time()
    for n, (book, files) in enumerate(todo, 1):
        nb = json.loads(book.read_text())
        cell = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": PREPARE_KEYS.splitlines(keepends=True)}
        if nb.get("nbformat_minor", 0) >= 5:
            cell["id"] = "akf-prepare-keys"
        nb["cells"].insert(0, cell)
        temp = lab_dir / f".prepare_{book.name}"          # next to the original, so the notebook's relative paths still work
        temp.write_text(json.dumps(nb))
        for f in files:                                   # so a file left by an earlier run cannot pass for this run's result
            (art / f).unlink(missing_ok=True)
        print(f"[{n}/{len(todo)}] {book.name} ...", flush=True)
        t0 = time.time()
        try:
            done = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--allow-errors",
                                   "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=akf-prepare",
                                   "--output", book.stem, "--output-dir", str(runs), str(temp)], cwd=lab_dir, env=env)
        finally:
            temp.unlink(missing_ok=True)
        errors = _cell_errors(runs / book.name)
        missing = [f for f in files if not (art / f).exists()]
        if done.returncode != 0 or missing:
            print(f"\n{book.name} did not finish: " + (f"it did not save {', '.join(missing)}." if missing else "the notebook could not be run."))
            for i, error in errors[:3]:
                print(f"  cell {i}: {error}")
            print(f"The run, with every cell's output, is saved as artifacts/prepare_runs/{book.name}.\n"
                  "Fix the cause and run --prepare again. It continues from this notebook.")
            sys.exit(1)
        print(f"      done in {(time.time() - t0) / 60:.1f} min"
              + (f". {len(errors)} cell(s) in optional parts failed (see artifacts/prepare_runs/{book.name}); the results it must save are there." if errors else "."), flush=True)
    print(f"Prepare: finished in {(time.time() - started) / 60:.0f} min.")


def check_port(parser, host, port):
    """Stop before the slow data load if the port is taken."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError:
            parser.error(f"Port {port} is already in use. Stop what is using it, or pick another one with --port.")


def main(argv=None):
    p = argparse.ArgumentParser(description="Interactive merchandising agent on the Agent Knowledge Foundation lab.")
    p.add_argument("--lab", default=os.getenv("AKF_LAB_DIR", str(PAGE.parent)), help="the lab folder: holds akf.py and artifacts/")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8050)
    p.add_argument("--record-cpu", action="store_true", help="time the data steps on the CPU once, then exit")
    p.add_argument("--prepare", action="store_true", help="run the lab's notebooks 00-06 if their results are missing, then exit")
    p.add_argument("--scale", type=int, default=1, help="benchmark mode: copy the sales N times (new shoppers each time), for example 2 or 3")
    a = p.parse_args(argv)
    if a.prepare:                       # prepare only: run the notebooks, then stop. Start the app with a second command.
        return prepare(p, a.lab)
    if a.record_cpu:
        return record_cpu(a.lab, a.scale)
    if not PAGE.exists():
        p.error(f"index.html must sit next to app.py ({PAGE.parent})")
    check_port(p, a.host, a.port)
    print("Loading the lab on the GPU...")
    lab = Lab(a.lab, scale=a.scale)
    saved = cpu_file(lab)
    serve(lab, a.host, a.port, json.loads(saved.read_text()) if saved.exists() else {})


if __name__ == "__main__":
    main()
