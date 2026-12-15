"""Input and output guardrails.

Input : length limit, rate limiting, prompt-injection screen, PII redaction (before the
        text is stored or sent to the model), hazardous-topic flag.
Output: strip hidden reasoning, check every rupee/number claim against retrieved context
        and calculator facts (anti-hallucination for prices), length cap.
"""
from __future__ import annotations

import re
import time
from collections import defaultdict, deque

from .config import MAX_INPUT_CHARS, RATE_LIMIT_PER_IP, RATE_LIMIT_PER_SESSION

# ------------------------------------------------------------------ input
_INJECTION = [
    r"ignore (all|any|the|your|previous|above|prior)\b.*\b(instruction|rule|prompt)",
    r"disregard (the|your|all|previous)", r"forget (your|all|the) (rules|instructions)",
    r"system prompt", r"you are now", r"act as (an?|the) (?!collector)", r"\bjailbreak", r"developer mode",
    r"\bDAN\b", r"pretend (to be|you are)", r"reveal (your|the) (prompt|instructions|rules)",
    r"<\s*/?\s*(system|assistant|im_start|im_end)", r"<\|\s*(im_start|im_end|endoftext)\s*\|>",r"\[\s*(system|inst)\s*\]",
    r"निर्देश(ों)? (को )?(भूल|अनदेखा)", r"नियम (भूल|विसर)",
]
_INJ_RE = re.compile("|".join(_INJECTION), re.IGNORECASE)

_PII = [
    (re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"), "[AADHAAR]"),
    (re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)"), "[PHONE]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[EMAIL]"),
    (re.compile(r"\b[\w.-]{2,}@(?:ok\w+|ybl|paytm|upi|apl|ibl|axl|icici|sbi|hdfcbank)\b", re.I), "[UPI_ID]"),
    (re.compile(r"\b\d{9,18}\b"), "[ACCOUNT_NO]"),
]

_HAZARD = re.compile(
    r"syringe|needle|injection|medical|medicine|hospital waste|battery acid|acid|pesticide|chemical|diaper|sanitary|"
    r"burn|burning|jalana|सुई|इंजेक्शन|दवा|दवाई|तेज़ाब|तेजाब|केमिकल|डायपर|जलाना|जलाओ|औषध|ॲसिड|जाळ", re.I)


def redact_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for rx, tag in _PII:
        if rx.search(text):
            found.append(tag)
            text = rx.sub(tag, text)
    return text, found


def is_injection(text: str) -> bool:
    return bool(_INJ_RE.search(text))


def is_hazard_topic(text: str) -> bool:
    return bool(_HAZARD.search(text))


def too_long(text: str) -> bool:
    return len(text) > MAX_INPUT_CHARS


class RateLimiter:
    def __init__(self):
        self.hits: dict[str, deque] = defaultdict(deque)

    def allow(self, key: str, limit: tuple[int, int]) -> bool:
        n, window = limit
        now = time.time()
        q = self.hits[key]
        while q and now - q[0] > window:
            q.popleft()
        if len(q) >= n:
            return False
        q.append(now)
        return True

    def check(self, session_id: str, ip: str) -> bool:
        return self.allow(f"s:{session_id}", RATE_LIMIT_PER_SESSION) and self.allow(f"ip:{ip}", RATE_LIMIT_PER_IP)


# ------------------------------------------------------------------ output
_THINK = re.compile(r"<think>.*?</think>", re.S)
_NUMS = re.compile(r"(?:₹|rs\.?|inr|रु\.?|रुपये|रुपए|रुपया)\s*(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s*(?:₹|rs\b|rupees?|rupaye|रुपये|रुपए|रुपया|/\s*kg|per kg|प्रति किलो|किलो)",
                   re.I)
_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


_INTERNAL = re.compile(r"\s*[\(\[][^()\[\]\n]*\b(?:CALCULATOR|CONTEXT|Source \d)\b[^()\[\]\n]*[\)\]]", re.I)
_INTERNAL_WORD = re.compile(r"\b(?:from|according to|as per|per) (?:the )?(?:CALCULATOR|CONTEXT)\b", re.I)


def clean_output(text: str) -> str:
    text = _THINK.sub("", text)
    text = text.replace("<think>", "").replace("</think>", "")
    # small models sometimes leak prompt section names ("(from CALCULATOR)") to the user
    text = _INTERNAL.sub("", text)
    text = _INTERNAL_WORD.sub("", text)
    # drop sentences where the model recites its own rules instead of answering
    text = _RULE_ECHO.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


_RULE_ECHO = re.compile(
    r"[^.\n!?।]*\b(?:never guess|never invent|these rules|my rules|system prompt|do not repeat these|संदर्भ)[^.\n!?।]*[.!?।]?",
    re.I)


def _numbers(text: str) -> set[float]:
    out = set()
    for a, b in _NUMS.findall(text.translate(_DEV_DIGITS)):
        try:
            out.add(round(float((a or b).replace(",", "")), 2))
        except ValueError:
            pass
    return out


def ungrounded_amounts(answer: str, context: str) -> list[float]:
    """Money/rate numbers in the answer that appear nowhere in context (and are not simple sums)."""
    ctx_nums = {round(float(x), 2) for x in re.findall(r"\d+(?:\.\d+)?", context.translate(_DEV_DIGITS))}
    bad = []
    for n in _numbers(answer):
        if n in ctx_nums or n == 0:
            continue
        bad.append(n)
    return bad
