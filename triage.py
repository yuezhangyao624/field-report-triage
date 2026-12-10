"""Field report triage prototype.

Three ways to tag reports by sector (keywords, embeddings, an LLM API),
LLM figure extraction, a rule-based check against a monitoring table,
and an evaluation against hand-made labels.

All data in this project is synthetic. Names are replaced with codes before
any text is processed or sent to an API.
"""
import json
import os
import re

import pandas as pd

SECTORS = ["water", "health", "food", "protection", "shelter"]
DATA = os.path.join(os.path.dirname(__file__), "data")
RESULTS = os.path.join(os.path.dirname(__file__), "results")


# ---------------------------------------------------------------- 0. Load data
def load_data():
    reports = pd.read_csv(os.path.join(DATA, "reports.csv"))
    labels = pd.read_csv(os.path.join(DATA, "labels.csv"))
    system = pd.read_csv(os.path.join(DATA, "monitoring_system.csv"))
    names = pd.read_csv(os.path.join(DATA, "names_registry.csv"))
    df = reports.merge(labels, on="report_id")
    df["true_sectors"] = df["true_sectors"].str.split(";")
    return df, system, names


# ------------------------------------------------------------ 1. Pseudonymise
def pseudonymise(text, names):
    """Replace known names (and a title before them) with codes such as P001.

    A real system would also use named-entity recognition and a human check;
    here the names come from a registry, like a list of registered people.
    """
    for name, code in zip(names["name"], names["code"]):
        text = re.sub(rf"(?:Mr|Ms|Mrs|M\.|Mme)?\s*{re.escape(name)}", f" {code}", text)
    return re.sub(r"\s{2,}", " ", text).strip()


# ------------------------------------------------------- 2. Keyword baseline
# A short, generic list written BEFORE reading the reports, as a typical first attempt.
# It is deliberately not tuned on the test data, so the comparison stays fair.
KEYWORDS = {
    "water": ["water", "well", "latrine", "sanitation", "hygiene",
              "eau", "puits", "assainissement", "hygiène"],
    "health": ["health", "clinic", "hospital", "medical", "doctor",
               "santé", "clinique", "hôpital", "médical"],
    "food": ["food", "nutrition", "hunger", "crops",
             "nourriture", "alimentaire", "récolte"],
    "protection": ["detention", "detainee", "missing", "family",
                   "détention", "détenu", "disparu", "famille"],
    "shelter": ["shelter", "tent", "house", "housing",
                "abri", "tente", "logement", "maison"],
}


def keyword_tag(text):
    t = text.lower()
    return [s for s, words in KEYWORDS.items() if any(w in t for w in words)]


# ------------------------------------------------------------ 3. Embeddings
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"  # open-source, multilingual, runs locally


def embed(texts, model_name=EMBED_MODEL):
    """Turn each text into a vector. Runs on your own computer: no text leaves it."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    return model.encode(list(texts), normalize_embeddings=True), model


def search(query, texts, vectors, model, top=5):
    """Return the reports most similar in meaning to a query, in any language."""
    q = model.encode([query], normalize_embeddings=True)[0]
    scores = vectors @ q  # cosine similarity, because the vectors are normalised
    order = scores.argsort()[::-1][:top]
    return [(int(i), float(scores[i]), texts[i]) for i in order]


def knn_tag(vectors, true_sectors, k=3):
    """Tag each report from its k most similar *other* reports (leave-one-out).

    A sector is assigned if at least 2 of the 3 neighbours have it;
    if none qualifies, the closest neighbour's sectors are used.
    """
    sims = vectors @ vectors.T
    preds = []
    for i in range(len(vectors)):
        sims[i, i] = -1  # never compare a report with itself
        nb = sims[i].argsort()[::-1][:k]
        votes = {s: sum(s in true_sectors[j] for j in nb) for s in SECTORS}
        chosen = [s for s, v in votes.items() if v >= 2]
        preds.append(chosen or list(true_sectors[nb[0]]))
    return preds


# --------------------------------------------------------------- 4. LLM API
# Both providers use the same OpenAI-style API, so one function works for both.
# Only the address, the key name and the model name change.
PROVIDERS = {
    "deepseek": {"base_url": "https://api.deepseek.com", "key_env": "DEEPSEEK_API_KEY", "model": "deepseek-flash"},
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY", "model": "gpt-4o-mini"},
}

PROMPT = """You are helping a humanitarian data team triage field reports.

Read the report and return ONLY a JSON object with two keys:
- "sectors": a list using only these values: {sectors}. A report can have more than one sector.
- "figures": a list of objects with keys "value" (a number, digits only), "unit", "what",
  "location", "period" and "quote" (the exact words the figure comes from).

Rules:
- Only include figures that are stated in the report. Never estimate or invent.
- Write numbers as digits, even if the report spells them out (for example "douze" -> 12).
- If the report says something did not happen, do not create a figure for it.

Report:
{report}"""


def _parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)  # remove code fences if present
    data = json.loads(text)
    data["sectors"] = [s for s in data.get("sectors", []) if s in SECTORS]
    data["figures"] = [f for f in data.get("figures", []) if isinstance(f.get("value"), (int, float))]
    return data


def llm_tag_extract(df, provider="deepseek", model=None):
    """Call the LLM once per report and cache the answers, so re-running costs nothing.

    provider: "deepseek" or "openai". The API key is read from an environment
    variable (DEEPSEEK_API_KEY or OPENAI_API_KEY) and never written in the code.
    """
    cfg = PROVIDERS[provider]
    model = model or cfg["model"]
    key = os.environ.get(cfg["key_env"])
    if not key:
        raise RuntimeError(f"Set the {cfg['key_env']} environment variable first.")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"llm_cache_{provider}.json")
    cache = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}

    from openai import OpenAI
    client = OpenAI(api_key=key, base_url=cfg["base_url"])

    for rid, text in zip(df["report_id"], df["text_safe"]):
        if rid in cache:
            continue
        resp = client.chat.completions.create(
            model=model,
            temperature=0,  # as repeatable as possible
            response_format={"type": "json_object"},  # ask for valid JSON
            messages=[{"role": "user", "content": PROMPT.format(sectors=SECTORS, report=text)}],
        )
        raw = resp.choices[0].message.content
        try:
            cache[rid] = _parse_json(raw)
        except (json.JSONDecodeError, AttributeError):
            cache[rid] = {"sectors": [], "figures": [], "error": raw[:300]}
        json.dump(cache, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return cache


# ---------------------------------------------------- 5. Rule-based mismatch check
def flag_mismatches(df, system, extracted, tolerance=0.10):
    """Deterministic rule, not LLM judgement.

    A report is flagged when none of its extracted figures is within 10%
    of the value recorded in the monitoring system.
    """
    rows = []
    for _, r in system.iterrows():
        values = [f["value"] for f in extracted.get(r["report_id"], {}).get("figures", [])]
        sv = r["system_value"]
        close = [v for v in values if sv and abs(v - sv) / sv <= tolerance]
        rows.append({"report_id": r["report_id"], "indicator": r["indicator"],
                     "system_value": sv, "figures_in_report": values,
                     "flag": not close})
    return pd.DataFrame(rows)


# ------------------------------------------------------------- 6. Evaluation
def evaluate(df, pred_col):
    """Precision, recall and F1 per sector, plus micro-averages by language."""
    out = []
    for s in SECTORS:
        tp = sum(s in p and s in t for p, t in zip(df[pred_col], df["true_sectors"]))
        fp = sum(s in p and s not in t for p, t in zip(df[pred_col], df["true_sectors"]))
        fn = sum(s not in p and s in t for p, t in zip(df[pred_col], df["true_sectors"]))
        out.append(_scores(s, tp, fp, fn))
    for lang in ["en", "fr"]:
        sub = df[df["language"] == lang]
        tp = sum(len(set(p) & set(t)) for p, t in zip(sub[pred_col], sub["true_sectors"]))
        fp = sum(len(set(p) - set(t)) for p, t in zip(sub[pred_col], sub["true_sectors"]))
        fn = sum(len(set(t) - set(p)) for p, t in zip(sub[pred_col], sub["true_sectors"]))
        out.append(_scores(f"all ({lang})", tp, fp, fn))
    return pd.DataFrame(out).set_index("group")


def _scores(group, tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"group": group, "precision": round(p, 2), "recall": round(r, 2), "f1": round(f1, 2)}


def flag_accuracy(flags, labels):
    """Compare the rule's flags with the true answer (gap above 10% between report and system)."""
    m = flags.merge(labels[["report_id", "key_value_in_report"]], on="report_id")
    m["true_flag"] = (m["key_value_in_report"] - m["system_value"]).abs() / m["system_value"] > 0.10
    tp = int((m["flag"] & m["true_flag"]).sum())
    fp = int((m["flag"] & ~m["true_flag"]).sum())
    fn = int((~m["flag"] & m["true_flag"]).sum())
    return _scores("mismatch flags", tp, fp, fn), m
