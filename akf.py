"""
Shared helpers for the Agent Knowledge Foundation retail merchandising lab.

Hosted NVIDIA NIM endpoints (build.nvidia.com) are used for every model call.
Set NVIDIA_API_KEY in your environment before importing this module.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path

import requests
from openai import OpenAI

# ---------------------------------------------------------------------------
# Paths and story constants (shared by every notebook)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "hm"          # Kaggle H&M CSVs
DOCS_DIR = ROOT / "data" / "docs"       # synthetic PDFs
ART = ROOT / "artifacts"                # outputs each notebook hands to the next
ART.mkdir(parents=True, exist_ok=True)

DROP_START, DROP_END = "2019-10-28", "2019-11-17"   # weeks 44-46 of 2019
AS_OF = "2019-11-17"                                 # "today" in the story
HOU_DAL = ["TX-HOU-01", "TX-HOU-02", "TX-DAL-01", "TX-DAL-02"]
NAIVE_OUTERWEAR_TYPES = ["Jacket", "Coat"]           # Level 1's first guess
PRICE_SCALE = 1000.0   # H&M prices are anonymised/scaled; multiply for display "$"

# ---------------------------------------------------------------------------
# NIM endpoints / model ids  (override with env vars if they change)
# ---------------------------------------------------------------------------
BASE_URL = os.getenv("NIM_BASE_URL", "https://integrate.api.nvidia.com/v1")
LLM_MODEL = os.getenv("AKF_LLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
EMBED_MODEL = os.getenv("AKF_EMBED_MODEL", "nvidia/nemotron-3.5-embed-8b")
RERANK_MODEL = os.getenv("AKF_RERANK_MODEL", "nvidia/nemotron-3.5-rerank-8b")
RERANK_URL = os.getenv(
    "AKF_RERANK_URL",
    f"https://ai.api.nvidia.com/v1/retrieval/{RERANK_MODEL}/reranking",
)
PARSE_MODEL = os.getenv("AKF_PARSE_MODEL", "nvidia/nemotron-3.5-parse")
PARSE_URL = os.getenv(
    "AKF_PARSE_URL",
    f"https://ai.api.nvidia.com/v1/retrieval/{PARSE_MODEL}/parse",
)


def _api_key() -> str:
    key = os.getenv("NVIDIA_API_KEY")
    if not key:
        raise RuntimeError("Set NVIDIA_API_KEY (get one at https://build.nvidia.com).")
    return key


_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(base_url=BASE_URL, api_key=_api_key())
    return _client


# ---------------------------------------------------------------------------
# Nemotron Parse: PDF -> page images -> markdown text
# ---------------------------------------------------------------------------
def pdf_to_images(pdf_path: str | Path, scale: float = 2.0):
    """Rasterise each PDF page. scale=2.0 turns a US-letter page into ~1224x1584 px,
    inside Nemotron Parse's recommended 1024x1280 .. 1664x2048 range."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(pdf_path))
    return [page.render(scale=scale).to_pil() for page in pdf]


_TAG = re.compile(r"<(?:x|y)_[\d.]+>|<class_[^>]+>|</?s>|<predict_[a-z_]+>|<output_[a-z_]+>")


def _clean_parse_output(raw: str) -> str:
    """Strip Nemotron Parse's bbox/class tokens, keep the markdown text.
    (For bboxes/classes use postprocessing.py from the HF model repo instead.)"""
    text = _TAG.sub("\n", raw)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def parse_page_raw(image) -> str:
    """Nemotron Parse output for one page image, including its bounding-box and class tokens."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)
    r = requests.post(
        PARSE_URL,
        headers={"Authorization": f"Bearer {_api_key()}", "Accept": "application/json"},
        files={"document": ("page.png", buf, "image/png")},
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["content"]


_ELEM = re.compile(r"<x_([\d.]+)><y_([\d.]+)>(.*?)<x_([\d.]+)><y_([\d.]+)><class_([^>]+)>", re.S)


def parse_elements(raw: str) -> list[dict]:
    """Split raw Nemotron Parse output into layout elements.
    Each element has a class (Title, Text, Table, ...) and a box in page fractions (0-1, origin top-left)."""
    return [{"class": m[6], "x0": float(m[1]), "y0": float(m[2]), "x1": float(m[4]), "y1": float(m[5]),
             "text": m[3].strip()} for m in _ELEM.finditer(raw)]


def latex_table_to_frame(text: str):
    """Nemotron Parse writes tables as LaTeX tabular. Turn one into a pandas DataFrame (first row = header)."""
    import pandas as pd

    body = re.search(r"\\begin\{tabular\}(?:\{[^}]*\})?(.*?)\\end\{tabular\}", text, re.S)
    body = (body.group(1) if body else text).replace("\\hline", "")
    rows = []
    for row in re.split(r"\\\\", body):
        if row.strip():
            cells = [c.strip() for c in re.split(r"(?<!\\)&", row)]
            rows.append([re.sub(r"\\([%$&_#])", r"\1", c) for c in cells])
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    return pd.DataFrame(rows[1:], columns=rows[0])


def parse_pdf(pdf_path: str | Path) -> list[dict]:
    """Returns [{'source': file name, 'page': 1-based page, 'text': markdown, 'raw': model output}, ...]."""
    pdf_path = Path(pdf_path)
    pages = []
    for i, img in enumerate(pdf_to_images(pdf_path)):
        raw = parse_page_raw(img)
        pages.append({"source": pdf_path.name, "page": i + 1, "text": _clean_parse_output(raw), "raw": raw})
    return pages


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    """Paragraph-aware chunking. A chunk never starts mid-paragraph: the overlap is the previous
    paragraph, and only when that paragraph is short (so a long table is not half-repeated)."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, cur, prev = [], "", ""
    for p in paras:
        if cur and len(cur) + len(p) + 2 > max_chars:
            chunks.append(cur)
            cur = prev if len(prev) <= overlap else ""
        cur = f"{cur}\n\n{p}" if cur else p
        prev = p
    if cur:
        chunks.append(cur)
    return chunks


# ---------------------------------------------------------------------------
# Nemotron Embed + cuVS + Nemotron Rerank
# ---------------------------------------------------------------------------
def embed(texts: list[str], input_type: str, batch: int = 32):
    """input_type = 'passage' when indexing, 'query' when searching.
    Returns an L2-normalised cupy float32 matrix (n, 2048)."""
    import cupy as cp

    out = []
    for i in range(0, len(texts), batch):
        r = client().embeddings.create(
            model=EMBED_MODEL,
            input=texts[i:i + batch],
            encoding_format="float",
            extra_body={"input_type": input_type, "truncate": "END"},
        )
        out.extend(d.embedding for d in r.data)
    m = cp.asarray(out, dtype=cp.float32)
    return m / cp.linalg.norm(m, axis=1, keepdims=True)


def build_index(vectors):
    """Exact inner-product index on GPU. For millions of chunks switch to
    cuvs.neighbors.cagra (see notebook 03)."""
    from cuvs.neighbors import brute_force

    return brute_force.build(vectors, metric="inner_product")


def search_index(index, query_vectors, k: int):
    import cupy as cp
    from cuvs.neighbors import brute_force

    distances, neighbors = brute_force.search(index, query_vectors, k)
    return cp.asarray(distances).get(), cp.asarray(neighbors).get()


def rerank(query: str, passages: list[str], top_n: int = 5) -> list[tuple[int, float]]:
    """Returns [(passage_index, logit), ...] best first."""
    r = requests.post(
        RERANK_URL,
        headers={"Authorization": f"Bearer {_api_key()}", "Accept": "application/json"},
        json={
            "model": RERANK_MODEL,
            "query": {"text": query},
            "passages": [{"text": p} for p in passages],
            "truncate": "END",
        },
        timeout=60,
    )
    r.raise_for_status()
    ranks = sorted(r.json()["rankings"], key=lambda x: -x["logit"])
    return [(x["index"], x["logit"]) for x in ranks[:top_n]]


class DocRetriever:
    """Embed -> cuVS -> Rerank over the parsed document chunks saved by notebook 03."""

    def __init__(self, chunks_path=ART / "doc_chunks.parquet", emb_path=ART / "doc_embeddings.npy"):
        import cupy as cp
        import numpy as np
        import pandas as pd

        self.chunks = pd.read_parquet(chunks_path)
        self.index = build_index(cp.asarray(np.load(emb_path)))

    def search(self, query: str, k: int = 20, top_n: int = 4) -> list[dict]:
        q = embed([query], input_type="query")
        _, nbrs = search_index(self.index, q, k=min(k, len(self.chunks)))
        cands = self.chunks.iloc[nbrs[0]].reset_index(drop=True)
        best = rerank(query, cands["text"].tolist(), top_n=top_n)
        return [
            {"source": cands.loc[i, "source"], "page": int(cands.loc[i, "page"]),
             "text": cands.loc[i, "text"], "score": round(float(s), 3)}
            for i, s in best
        ]


# ---------------------------------------------------------------------------
# Nemotron LLM
# ---------------------------------------------------------------------------
def chat(messages: list[dict], tools: list[dict] | None = None, thinking: bool = False, **kw):
    """Chat completion with Nemotron. Reasoning is off by default for speed."""
    params = dict(
        model=LLM_MODEL,
        messages=messages,
        temperature=kw.pop("temperature", 0.6),
        top_p=kw.pop("top_p", 0.95),
        max_tokens=kw.pop("max_tokens", 4096),
        stream=False,
        extra_body={"chat_template_kwargs": {"enable_thinking": thinking}},
        **kw,
    )
    if tools:
        params["tools"] = tools
        params["tool_choice"] = "auto"
    return client().chat.completions.create(**params).choices[0].message


def ask(prompt: str, system: str | None = None, **kw) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    return chat(msgs, **kw).content


# ---------------------------------------------------------------------------
# Level 1 analysis, reused by later notebooks and by the agent
# ---------------------------------------------------------------------------
def article_ids_for(articles, definition):
    """Article ids for a category definition.
    `definition` is either a list of product types (Level 1's first guess) or the certified
    definition saved by notebook 02, which names a column and the values that qualify."""
    if isinstance(definition, dict) and definition.get("column"):
        return articles.loc[articles[definition["column"]].isin(definition["values"]), "article_id"]
    types = definition["product_types"] if isinstance(definition, dict) else definition
    return articles.loc[articles["product_type_name"].isin(types), "article_id"]


def outerwear_article_ids(articles, product_types):
    return article_ids_for(articles, product_types)


def weekly_change(tx, articles, stores, product_types: list[str], state: str = "TX",
                  start: str = DROP_START, end: str = DROP_END) -> dict:
    """Units sold per week for a category in one state vs the rest of the chain,
    comparing [start, end] with the 4 weeks before. Works with pandas or cudf frames.
    `product_types` may also be the certified definition dict from notebook 02."""
    import pandas as pd

    ids = article_ids_for(articles, product_types)
    t = tx[tx["article_id"].isin(ids)].merge(stores[["store_id", "state"]], on="store_id")
    t = t.assign(region=t["state"].where(t["state"] == state, "Rest of chain"))
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    pre_start = start_ts - pd.Timedelta(weeks=4)

    def units(lo, hi):
        w = t[(t["t_dat"] >= lo) & (t["t_dat"] <= hi)]
        n_weeks = max(1, ((hi - lo).days + 1) / 7)
        return (w.groupby("region").size() / n_weeks)

    before = units(pre_start, start_ts - pd.Timedelta(days=1))
    during = units(start_ts, end_ts)
    df = pd.DataFrame({"units_per_week_before": _to_pd(before),
                       "units_per_week_during": _to_pd(during)})
    df["pct_change"] = (df["units_per_week_during"] / df["units_per_week_before"] - 1) * 100
    label = product_types.get("rule") if isinstance(product_types, dict) else product_types
    return {"definition": label, "window": [start, end],
            "table": df.round(1).reset_index().to_dict(orient="records")}


def _to_pd(s):
    return s.to_pandas() if hasattr(s, "to_pandas") else s


def save_json(obj, name: str):
    (ART / name).write_text(json.dumps(obj, indent=2, default=str))


def load_json(name: str):
    return json.loads((ART / name).read_text())


# ---------------------------------------------------------------------------
# Level 6 helpers, reused by the what-if tool in notebook 07
# ---------------------------------------------------------------------------
def haversine_miles(lat1, lon1, lat2, lon2):
    """Straight-line distance in miles. Works on scalars or numpy arrays (broadcasts)."""
    import numpy as np

    la1, lo1, la2, lo2 = (np.radians(np.asarray(v, dtype="float64")) for v in (lat1, lon1, lat2, lon2))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))


def solve_transfer_plan(supply: dict, need: dict, profit: dict, integer: bool = True,
                        time_limit: float = 30, log: bool = False) -> dict:
    """The Level 6 transfer model in cuOpt.
    supply: {sender: units it may ship}, need: {receiver: units it can use},
    profit: {(sender, receiver): margin minus transfer cost per unit}.
    Maximises total profit. Returns status, objective, solve time, flows and the Problem."""
    import operator
    from functools import reduce

    from cuopt.linear_programming.problem import CONTINUOUS, INTEGER, MAXIMIZE, Problem
    from cuopt.linear_programming.solver_settings import SolverSettings

    lanes = {k: p for k, p in profit.items() if p > 0 and supply.get(k[0], 0) > 0 and need.get(k[1], 0) > 0}
    if not lanes:
        return {"status": "NoProfitableLanes", "objective": 0.0, "solve_time": 0.0, "flows": {}, "problem": None}
    total = lambda terms: reduce(operator.add, terms)
    prob = Problem("transfer_plan")
    x = {k: prob.addVariable(lb=0, vtype=INTEGER if integer else CONTINUOUS, name=f"x_{k[0]}_{k[1]}")
         for k in lanes}
    for i in {k[0] for k in lanes}:
        prob.addConstraint(total([v for k, v in x.items() if k[0] == i]) <= float(supply[i]), name=f"supply_{i}")
    for j in {k[1] for k in lanes}:
        prob.addConstraint(total([v for k, v in x.items() if k[1] == j]) <= float(need[j]), name=f"need_{j}")
    prob.setObjective(total([v * float(lanes[k]) for k, v in x.items()]), sense=MAXIMIZE)
    settings = SolverSettings()
    settings.set_parameter("time_limit", time_limit)
    settings.set_parameter("log_to_console", log)
    prob.solve(settings)
    flows = {k: float(v.getValue()) for k, v in x.items()}
    return {"status": prob.Status.name, "objective": float(prob.ObjValue), "solve_time": float(prob.SolveTime),
            "flows": {k: u for k, u in flows.items() if u > 1e-6}, "problem": prob}
