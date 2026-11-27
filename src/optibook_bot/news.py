"""Tiny rule-based news scorer. Start here, then refine the word lists after reading real posts
(exports/feeds.csv) and checking reactions with `explore.py`. Upgrade to an LLM/transformer only if rules plateau."""
from __future__ import annotations
import re

from .recorder import tickers_in

POS = {"beat", "beats", "raise", "raises", "raised", "record", "surge", "surges", "soar", "soars", "upgrade",
       "upgraded", "partnership", "deal", "wins", "approval", "strong", "bullish", "buyback", "outperform",
       "growth", "demand", "launch", "breakthrough", "exceeds", "rally"}
NEG = {"miss", "misses", "cut", "cuts", "downgrade", "downgraded", "lawsuit", "probe", "investigation", "ban",
       "recall", "weak", "bearish", "plunge", "plunges", "falls", "drop", "drops", "delay", "delayed", "fraud",
       "shortage", "fire", "outage", "resigns", "sanctions", "tariff", "tariffs", "warning", "loss"}


def score(text: str) -> float:
    words = re.findall(r"[a-z']+", text.lower())
    p = sum(w in POS for w in words); n = sum(w in NEG for w in words)
    return 0.0 if p == n else (p - n) / (p + n)


def signals(text: str) -> dict[str, float]:
    """{ticker: sentiment in [-1, 1]} for tickers mentioned in the post."""
    s = score(text)
    return {t: s for t in tickers_in(text)} if s else {}
