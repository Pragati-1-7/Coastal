"""Deterministic price list + earnings calculator.

The chatbot never does arithmetic itself: when a message contains a quantity and a
material, the calculator computes the amount and the result is given to the LLM as a fact.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from .config import PRICES_FILE


@lru_cache(maxsize=1)
def load_prices() -> dict:
    with open(PRICES_FILE, encoding="utf-8") as f:
        return json.load(f)


def categories() -> list[dict]:
    return load_prices()["categories"]


def by_id(cid: str) -> dict | None:
    return next((c for c in categories() if c["id"] == cid), None)


def estimate(items: dict[str, float]) -> dict:
    lines, total, total_low, total_high = [], 0.0, 0.0, 0.0
    for cid, qty in items.items():
        c = by_id(cid)
        if not c or qty is None or qty <= 0:
            continue
        qty = min(float(qty), 10000.0)  # sanity cap
        rate = c["plasticpay_rate"] + c["brand_bonus"]
        amount = round(qty * rate, 2)
        lines.append({
            "id": cid, "name": c["names"]["en"], "names": c["names"], "qty": qty, "unit": c["unit"],
            "plasticpay_rate": c["plasticpay_rate"], "brand_bonus": c["brand_bonus"], "rate_total": rate,
            "amount": amount, "market_low": round(qty * c["market_min"], 2), "market_high": round(qty * c["market_max"], 2),
            "below_minimum": qty < c["min_qty"], "min_qty": c["min_qty"],
        })
        total += amount
        total_low += qty * c["market_min"]
        total_high += qty * c["market_max"]
    return {"lines": lines, "total": round(total, 2), "market_low": round(total_low, 2),
            "market_high": round(total_high, 2), "green_points": round(sum(
                l["qty"] * (2 if l["id"] == "multilayer" else 1) for l in lines if l["unit"] == "kg"), 1)}


def price_table_markdown() -> str:
    """Rendered into the knowledge base at ingest time so the RAG and calculator always agree."""
    meta = load_prices()["meta"]
    out = [f"# PlasticPay price list ({meta['city']}, updated {meta['updated']})", "", meta["note"], ""]
    for c in categories():
        n = c["names"]
        out += [
            f"## {n['en']} / {n['hi']} / {n['mr']}",
            f"- PlasticPay pays {c['plasticpay_rate']} rupees per {c['unit']}"
            + (f" plus a brand bonus of {c['brand_bonus']} rupees per {c['unit']} (total {c['plasticpay_rate'] + c['brand_bonus']} rupees per {c['unit']})." if c["brand_bonus"] else "."),
            f"- Typical Mumbai kabadi/scrap market rate: {c['market_min']} to {c['market_max']} rupees per {c['unit']}.",
            f"- Minimum quantity per sale: {c['min_qty']} {c['unit']}.",
            f"- Who buys it: {'; '.join(c['buyers'])}.",
            f"- How to prepare: {c['prep']}",
            f"- Also called: {', '.join(c['keywords'][:12])}.",
            "",
        ]
    return "\n".join(out)


# ---------------------------------------------------------------- chat intent
_NUM = r"(\d+(?:[.,]\d+)?)"
_UNIT = r"(?:kg|kgs|kilo|kilos|kilogram|किलो|कि\.ग्रा|ग्राम|gram|grams|g|litre|liter|l|लीटर|लिटर)"
# no \b at the end: Devanagari vowel signs are not \w, so \b fails after "किलो"
_QTY_RE = re.compile(_NUM + r"\s*(" + _UNIT + r")(?![a-z])", re.IGNORECASE)
_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def parse_quantities(text: str) -> dict[str, float]:
    """Find '<number> <unit> <material>' or '<material> <number> <unit>' pairs."""
    t = text.translate(_DEV_DIGITS).lower()
    found: dict[str, float] = {}
    kw = sorted(((k.lower(), c["id"]) for c in categories() for k in c["keywords"]), key=lambda x: -len(x[0]))
    for m in _QTY_RE.finditer(t):
        qty = float(m.group(1).replace(",", "."))
        unit = m.group(2)
        if unit in ("ग्राम", "gram", "grams", "g"):
            qty /= 1000
        window_after, window_before = t[m.end(): m.end() + 40], t[max(0, m.start() - 40): m.start()]
        best = None
        for zone in (window_after, window_before):
            hits = [(zone.find(k), cid) for k, cid in kw if k in zone]
            if hits:
                # nearest keyword to the number
                best = min(hits, key=lambda h: h[0] if zone is window_after else len(zone) - h[0])[1]
                break
        if best:
            found[best] = found.get(best, 0) + qty
    return found
