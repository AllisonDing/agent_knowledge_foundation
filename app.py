"""Merchandising agent: one file for the data, the eight tools, the agent loop and the web server.

Put this file and index.html in the same folder, then:

    python app.py --lab /path/to/agent_knowledge_foundation_v3

and open the address it prints. The lab folder is the one that holds akf.py and the artifacts/
directory, so run its notebooks 00-07 once first and set NVIDIA_API_KEY. If app.py and index.html sit
inside the lab folder, `python app.py` is enough.

    python app.py --lab PATH --record-cpu

times the two cuDF tools on pandas (same code, on the CPU) and saves the seconds, so the screen can
show "same step on CPU" next to the GPU time. Run it once; it is slow and needs several GB of memory.

How it fits together:
  1. Lab     loads the lab's tables once (cuDF) and turns names such as "outerwear" or "Texas" into data filters
  2. Tools   eight functions; each returns {finding, llm, view}: a sentence, facts for the model, a chart for the screen
  3. Agent   the language model picks tools; run() yields one event per step
  4. Server  sends index.html and streams those events to it (Python standard library only)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

__version__ = "0.1.0"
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
    def __init__(self, lab_dir, engine: str = "gpu"):
        lab_dir = Path(lab_dir).expanduser().resolve()
        if not (lab_dir / "akf.py").exists():
            raise FileNotFoundError(f"{lab_dir} has no akf.py. Point --lab at the lab folder.")
        if str(lab_dir) not in sys.path:
            sys.path.insert(0, str(lab_dir))
        import akf

        self.akf, self.engine, self.dir = akf, engine, lab_dir
        if engine == "gpu":
            import cudf as xdf
        else:
            xdf = pd
        self.today = pd.Timestamp(akf.AS_OF)

        tx = xdf.read_parquet(akf.ART / "transactions.parquet",
                              columns=["t_dat", "week", "customer_idx", "article_id", "store_id"])
        tx = tx[tx["t_dat"] <= self.today]                 # the story only knows what happened up to "today"
        articles = xdf.read_parquet(akf.ART / "articles.parquet",
                                    columns=["article_id", "product_type_name", "garment_group_name"])
        stores = xdf.read_parquet(akf.ART / "stores.parquet")
        self.stores_pd = to_pd(stores)
        self.groups = sorted(to_pd(articles["garment_group_name"]).dropna().unique().tolist())
        self.types = sorted(to_pd(articles["product_type_name"]).dropna().unique().tolist())
        group_ids = xdf.DataFrame({"garment_group_name": self.groups, "node": list(range(len(self.groups)))})
        group_ids["node"] = group_ids["node"].astype("int32")
        # One wide table for every tool: a sale, its product, its category and its store's state
        self.sales = (tx.merge(articles, on="article_id").merge(group_ids, on="garment_group_name")
                        .merge(stores[["store_id", "state"]], on="store_id"))
        self.rows = int(len(self.sales))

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
    def retriever(self):
        if self._retriever is None:
            self._retriever = self.akf.DocRetriever()      # Nemotron Embed -> cuVS -> Nemotron Rerank
        return self._retriever

# ==================================================================================================
# 2. The tools. Each takes the Lab plus plain arguments and returns {finding, llm, view}.
#    The DataFrame steps use only the pandas API, so the same code runs on cuDF (GPU) and pandas (CPU).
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
    s = lab.sales
    wk = to_pd(s[(s["week"] >= first) & (s["week"] <= last)]
               .groupby(["week", "state", "garment_group_name"]).size().reset_index(name="units"))
    # Small from here on (weeks x states x categories), so the scoring is plain pandas on either engine
    units = wk.pivot_table(index="week", columns=["garment_group_name", "state"], values="units", fill_value=0).sort_index()
    base = units.iloc[:-weeks].mean()
    units, base = units.loc[:, base >= 150], base[base >= 150]          # tiny series are too noisy to score
    index = units / base                                                # each state: its own earlier level = 1
    typical = index.T.groupby(level="garment_group_name").median().T    # the typical state, per category and week
    rel = index.div(typical, axis=1, level="garment_group_name")        # seasonality and chain-wide moves cancel out
    before, scan = rel.iloc[:-weeks], rel.iloc[-weeks:]
    noise = pd.concat([before.std(), (1 / base) ** 0.5], axis=1).max(axis=1)      # never below the noise of counting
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
                "weeks_flagged": int(r["weeks_flagged"]), "first_week_flagged": _iso(r["first_week"])}
               for _, r in top.iterrows()]
    n = int(len(out))
    if flagged:
        f = flagged[0]
        finding = (f"{int(out['flagged'].sum())} of {n} state and category series are unusual. The largest: "
                   f"{f['category']} in {f['state']}, {f['change_vs_typical_state_pct']:+.0f}% against the typical state.")
    else:
        finding = f"Nothing unusual: all {n} state and category series are within their normal range."
    return {"finding": finding,
            "llm": {"series_scanned": n, "weeks_scanned": weeks, "flagged": flagged,
                    "method": "each state's units per garment group, relative to the typical (median) state and to the 8 weeks before"},
            "view": {"kind": "heatmap", "states": states, "groups": lab.groups, "cells": cells, "top": flagged,
                     "series": n, "weeks": weeks}}


# ------------------------------------------------------------------ cuDF: measure one category in one region
def measure_sales(lab, category: str, state: str | None = None, stores: list | None = None):
    cat = lab.category(category)
    label, ids = lab.region(state, stores)
    before, during, last = _windows(lab)
    s = lab.sales
    s = s[s[cat["column"]].isin(cat["values"]) & (s["week"] > last - pd.Timedelta(weeks=12)) & (s["week"] <= last)]
    s = s.assign(in_region=s["store_id"].isin(ids))
    wk = to_pd(s.groupby(["week", "in_region"]).size().reset_index(name="units")).pivot(
        index="week", columns="in_region", values="units").fillna(0).sort_index()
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
                    "difference_vs_rest_of_chain_pts": gap, "by_store": rows},
            "view": {"kind": "series", "weeks": [_iso(w) for w in wk.index], "series": series,
                     "window": [_iso(during), _iso(last)], "stores": rows, "certified": cat["certified"],
                     "note": f"units per week; the {BASE_WEEKS} weeks before the window = 100"}}


# ------------------------------------------------------------------ Nemotron Embed -> cuVS -> Nemotron Rerank
def search_documents(lab, query: str):
    hits = lab.retriever.search(query, top_n=4)
    if not hits:
        return {"finding": "No matching passages.", "llm": {"query": query, "passages": []},
                "view": {"kind": "evidence", "hits": []}}
    return {"finding": f"{len(hits)} passages found. Best match: {hits[0]['source']} p.{hits[0]['page']}.",
            "llm": {"query": query, "passages": [{**h, "text": h["text"][:900]} for h in hits]},
            "view": {"kind": "evidence", "hits": [{"source": h["source"], "page": int(h["page"]),
                                                  "text": " ".join(h["text"].split())[:260]} for h in hits]}}


def _host(x):
    """GPU array -> numpy; numpy passes through."""
    return x.get() if hasattr(x, "get") else np.asarray(x)


# ------------------------------------------------------------------ cuML: which stores, cuDF: which products
def explain_drivers(lab, category: str, state: str | None = None):
    from cuml.cluster import KMeans
    from cuml.metrics.cluster import silhouette_score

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
    return {"finding": finding,
            "llm": {"category": cat["label"], "method": "k-means on each store's weekly curve relative to the typical store",
                    "clusters": k, "silhouette_by_k": silhouette, "affected_stores": [r for r in rows if r["affected"]],
                    "unaffected_stores_in_state": [r["store"] for r in rows if state and r["state"] == lab.region(state)[0] and not r["affected"]],
                    "products_that_moved_most": products},
            "view": {"kind": "stores", "k": k, "silhouette": silhouette, "stores": rows, "products": products}}


# ------------------------------------------------------------------ cuGraph + cuDF: where demand went
def trace_demand(lab, category: str, state: str | None = None, stores: list | None = None):
    import cugraph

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

    # 2) Where shoppers' next baskets went: PageRank on the category-to-category graph (cuGraph)
    def pagerank(t):
        b = t[["customer_idx", "t_dat", "node"]].drop_duplicates().sort_values(["customer_idx", "t_dat"])
        b["next_node"] = b.groupby("customer_idx")["node"].shift(-1)
        e = b.dropna(subset=["next_node"])
        e = e[e["node"] != e["next_node"]]
        e = e.groupby(["node", "next_node"]).size().reset_index(name="weight")
        e["next_node"] = e["next_node"].astype("int32")
        e["weight"] = e["weight"].astype("float32")
        g = cugraph.Graph(directed=True)
        g.from_cudf_edgelist(e, source="node", destination="next_node", edge_attr="weight", store_transposed=True)
        return to_pd(cugraph.pagerank(g, alpha=0.85)).set_index("vertex")["pagerank"]

    pr = pd.DataFrame({name: pagerank(s[(s["in_region"] == r) & (s["period"] == p)])
                       for name, r, p in [("reg_pre", True, False), ("reg_dur", True, True),
                                          ("ctl_pre", False, False), ("ctl_dur", False, True)]})
    pr.index = [lab.groups[int(i)] for i in pr.index]
    excess = ((pr["reg_dur"] / pr["reg_pre"] - 1) - (pr["ctl_dur"] / pr["ctl_pre"] - 1)) * 100

    gainers = excess.drop(group, errors="ignore").sort_values(ascending=False).head(3)
    to = [{"category": name, "extra_units_per_week": round(float(gap[name])),
           "share_of_lost_pct": round(float(gap[name] / lost * 100), 1) if lost > 0 else None,
           "shopper_flow_change_pts": round(float(pts), 1)}
          for name, pts in gainers.items() if pts >= 3 and lost > 0 and gap.get(name, 0) >= 0.10 * lost]
    flow = [{"category": name, "excess_pts": round(float(v), 1)} for name, v in excess.sort_values().items()]
    losses = [x for x in flow if x["excess_pts"] < 0][:3]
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
                    "demand_went_to": to, "note": "The first destination is the strongest signal; smaller shares may be noise.",
                    "shopper_flow_shift_pts": {"largest_losses": losses, "largest_gains": gains}},
            "view": {"kind": "flows", "category": group, "region": label, "lost": round(lost), "to": to,
                     "losses": losses, "gains": gains}}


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

    saved, accuracy = lab.akf.ART / "forecast_daily.parquet", None
    if cat["certified"] and saved.exists() and weeks <= 4:
        f = pd.read_parquet(saved)
        fc = f[f["series"] == "forecast"].set_index("date")[list(daily.columns)].iloc[:weeks * 7]
        source = "saved by notebook 05"
        if (lab.akf.ART / "level5_forecast.json").exists():
            j = lab.akf.load_json("level5_forecast.json")
            accuracy = {"kumo_wape_pct": j.get("wape_pct"), "naive_wape_pct": j.get("naive_wape_pct")}
    else:
        fc, source = _kumo(lab, daily, weeks * 7), "Kumo-Forecast, run now"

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
                     "stores": rows, "source": source, "accuracy": accuracy}}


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
    {"name": "define_term", "rail": "terms", "title": "Define terms", "lib": "Auto-Ontology", "fn": define_term,
     "description": "The certified definition of a business term such as 'outerwear': the column rule, synonyms and source.",
     "params": {"term": {"type": "string"}}, "required": ["term"]},
    {"name": "scan_anomalies", "rail": "scan", "title": "Scan sales", "lib": "cuDF", "fn": scan_anomalies,
     "description": "Scan every state and garment group for unusual moves in the last six weeks. Use it first when the question "
                    "does not say where or when the problem is.", "params": {}, "required": []},
    {"name": "measure_sales", "rail": "scan", "title": "Scan sales", "lib": "cuDF", "fn": measure_sales,
     "description": "Weekly units for one category in one state or set of stores, the last 3 weeks against the 4 before, "
                    "compared with the rest of the chain and broken down by store.",
     "params": {"category": _CATEGORY, "state": _STATE, "stores": _STORES}, "required": ["category"]},
    {"name": "search_documents", "rail": "docs", "title": "Search documents", "lib": "Nemotron + cuVS", "fn": search_documents,
     "description": "Search promo calendars, supplier contracts and store policies. Returns passages to cite as [file p.N].",
     "params": {"query": {"type": "string"}}, "required": ["query"]},
    {"name": "explain_drivers", "rail": "drivers", "title": "Explain drivers", "lib": "cuML", "fn": explain_drivers,
     "description": "Which stores drive a category's change (clustering of store sales curves) and which product types moved most.",
     "params": {"category": _CATEGORY, "state": _STATE}, "required": ["category"]},
    {"name": "trace_demand", "rail": "graph", "title": "Trace demand", "lib": "cuGraph", "fn": trace_demand,
     "description": "Where lost demand for a garment group went: units lost against other stores, and which categories gained "
                    "shopper flow. Needs a state or a list of stores.",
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
RAIL = [{"key": "terms", "title": "Define terms", "lib": "Auto-Ontology"}, {"key": "scan", "title": "Scan sales", "lib": "cuDF"},
        {"key": "docs", "title": "Search documents", "lib": "Nemotron + cuVS"}, {"key": "drivers", "title": "Explain drivers", "lib": "cuML"},
        {"key": "graph", "title": "Trace demand", "lib": "cuGraph"}, {"key": "fcst", "title": "Forecast", "lib": "Kumo"},
        {"key": "plan", "title": "Plan", "lib": "cuOpt"}, {"key": "answer", "title": "Write answer", "lib": "Nemotron LLM"}]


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
                ok, for_model, finding, view = True, out["llm"], out["finding"], out["view"]
            except Exception as e:                      # hand the error to the model so it can correct the call
                ok, finding = False, f"{type(e).__name__}: {e}"
                for_model, view = {"error": finding}, {"kind": "error", "message": finding}
            seconds = time.time() - t0
            tool_seconds += seconds
            results.append(for_model)
            yield {"type": "tool_result", "id": n, "tool": name, "rail": spec["rail"] if spec else "answer", "ok": ok,
                   "seconds": round(seconds, 2), "cpu_seconds": cpu_times.get(name), "finding": finding, "view": view}
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(for_model, default=str)[:8000]})
    yield {"type": "answer", "text": "I stopped after too many tool calls without reaching an answer.",
           "grounding": check_grounding("", results), "llm_seconds": round(llm_seconds, 2),
           "tool_seconds": round(tool_seconds, 2), "seconds": round(time.time() - started, 2)}

# ==================================================================================================
# 4. The web server:  GET /  the screen   GET /api/info  what is loaded   POST /api/ask  events for one question
# ==================================================================================================

SUGGESTIONS = ["Why did outerwear sales drop in Texas, and what should we do?",
               "Scan every category and region for anything unusual.",
               "Is the Austin store part of the problem?",
               "What if each store could ship 1,200 units a week?",
               "How is knitwear doing in New York?"]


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
                        "categories": len(lab.groups), "engine": lab.engine, "rail": RAIL,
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


def serve(lab, host: str = "127.0.0.1", port: int = 8000, cpu_times: dict | None = None):
    httpd = ThreadingHTTPServer((host, port), make_handler(lab, cpu_times or {}))
    print(f"Merchandising agent ready on http://{host}:{port}  ({lab.rows:,} sales rows up to {lab.today:%b %d, %Y})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()

# ==================================================================================================
# 5. Start
# ==================================================================================================

def record_cpu(lab_dir):
    """Time the cuDF tools on pandas, with the same code, and save the seconds for the screen to show."""
    print("Loading the lab with pandas (this takes a while and several GB of memory)...")
    lab = Lab(lab_dir, engine="cpu")
    times = {}
    for name, call in [("scan_anomalies", lambda: scan_anomalies(lab)),
                       ("measure_sales", lambda: measure_sales(lab, "outerwear", state="TX"))]:
        t0 = time.time()
        call()
        times[name] = round(time.time() - t0, 2)
        print(f"  {name}: {times[name]}s on CPU")
    (lab.akf.ART / "app_cpu_times.json").write_text(json.dumps(times, indent=2))
    print("Saved to artifacts/app_cpu_times.json")


def main(argv=None):
    p = argparse.ArgumentParser(description="Interactive merchandising agent on the Agent Knowledge Foundation lab.")
    p.add_argument("--lab", default=os.getenv("AKF_LAB_DIR", str(PAGE.parent)), help="the lab folder: holds akf.py and artifacts/")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--record-cpu", action="store_true", help="time the cuDF tools on pandas once, then exit")
    a = p.parse_args(argv)
    if a.record_cpu:
        return record_cpu(a.lab)
    if not PAGE.exists():
        p.error(f"index.html must sit next to app.py ({PAGE.parent})")
    print("Loading the lab on the GPU...")
    lab = Lab(a.lab)
    saved = lab.akf.ART / "app_cpu_times.json"
    serve(lab, a.host, a.port, json.loads(saved.read_text()) if saved.exists() else {})


if __name__ == "__main__":
    main()
