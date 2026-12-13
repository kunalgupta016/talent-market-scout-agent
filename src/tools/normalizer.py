"""Normalization, salary parsing, deduplication, and compensation stats."""

import html
import re
import statistics
from typing import Any, Optional

from src.schemas import JobPosting

# Approximate FX rates to USD for cross-currency normalization (documented in RunNotes)
FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 0.012,
    "GBP": 1.27,
    "EUR": 1.08,
    "CAD": 0.72,
    "AUD": 0.65,
    "SGD": 0.75,
}

# Country code -> default currency mapping
COUNTRY_CURRENCY: dict[str, str] = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "uk": "GBP",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "ca": "CAD",
    "au": "AUD",
    "sg": "SGD",
}


def strip_html(text: str) -> str:
    """Remove HTML tags and collapse whitespace from job descriptions."""
    if not text:
        return ""
    unescaped = html.unescape(text)
    cleaned = re.sub(r"<[^>]+>", " ", unescaped)
    return re.sub(r"\s+", " ", cleaned).strip()


def convert_currency(amount: float, from_currency: str, to_currency: str) -> float:
    """Convert an amount from `from_currency` to `to_currency` via USD."""
    src = from_currency.upper()
    dst = to_currency.upper()
    if src == dst:
        return amount
    usd_val = amount * FX_TO_USD.get(src, 1.0)
    return round(usd_val / FX_TO_USD.get(dst, 1.0), 2)


def parse_salary_string(
    salary_str: str, default_currency: str = "USD"
) -> tuple[Optional[float], Optional[float], str]:
    """Parse free-text salary strings (e.g., '$50 - $70 / hr', '$120k-$150k/year').

    Returns (annual_min, annual_max, detected_currency).
    """
    if not salary_str or not isinstance(salary_str, str):
        return None, None, default_currency

    text = salary_str.strip()
    currency = default_currency.upper()
    if "₹" in text or "INR" in text.upper() or "LPA" in text.upper():
        currency = "INR"
    elif "£" in text or "GBP" in text.upper():
        currency = "GBP"
    elif "€" in text or "EUR" in text.upper():
        currency = "EUR"
    elif "$" in text or "USD" in text.upper():
        currency = "USD"

    # Extract numeric values (handling 'k' suffix like 120k)
    matches = re.findall(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*(k|K|lpa|LPA)?", text)
    values: list[float] = []
    for num_str, suffix in matches:
        val = float(num_str.replace(",", ""))
        if suffix.lower() == "k":
            val *= 1_000
        elif suffix.lower() == "lpa":
            val *= 100_000
        values.append(val)

    if not values:
        return None, None, currency

    # Determine period multiplier to annualize
    lower = text.lower()
    if any(tok in lower for tok in ("/hr", "per hour", "hourly", "/hour")):
        multiplier = 2080.0
    elif any(tok in lower for tok in ("/mo", "per month", "monthly", "/month")):
        multiplier = 12.0
    elif any(tok in lower for tok in ("/wk", "per week", "weekly")):
        multiplier = 52.0
    elif any(tok in lower for tok in ("/day", "per day", "daily")):
        multiplier = 260.0
    else:
        # Heuristic: values under 250 without 'lpa' are almost certainly hourly rates
        multiplier = 2080.0 if (max(values) < 250 and "lpa" not in lower) else 1.0

    sal_min = round(min(values) * multiplier, 2)
    sal_max = round(max(values) * multiplier, 2)
    return sal_min, sal_max, currency


def deduplicate_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Remove duplicate postings by ID and by (title, company, location) fingerprint."""
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    unique: list[JobPosting] = []

    for p in postings:
        pid = p.id.strip()
        key = (
            re.sub(r"\s+", " ", p.title.lower().strip()),
            re.sub(r"\s+", " ", p.company.lower().strip()),
            re.sub(r"\s+", " ", p.location.lower().strip()),
        )
        if pid in seen_ids or key in seen_keys:
            continue
        seen_ids.add(pid)
        seen_keys.add(key)
        unique.append(p)

    return unique


def compute_compensation_stats(
    postings: list[JobPosting], target_currency: str = "USD"
) -> dict[str, Any]:
    """Compute exact median, P25-P75 (middle 50%), and pay disclosure rate."""
    total = len(postings)
    if total == 0:
        return {
            "total_postings": 0,
            "disclosed_count": 0,
            "disclosure_rate_pct": 0.0,
            "currency": target_currency,
            "period": "annual",
            "median": None,
            "p25": None,
            "p75": None,
            "min": None,
            "max": None,
        }

    midpoints: list[float] = []
    for p in postings:
        s_min = p.salary_min_annual
        s_max = p.salary_max_annual
        if s_min is None and s_max is None:
            continue
        val = (
            (s_min + s_max) / 2.0
            if (s_min is not None and s_max is not None)
            else (s_min if s_min is not None else s_max)
        )
        if val is not None and val > 0:
            midpoints.append(convert_currency(val, p.currency, target_currency))

    disclosed = len(midpoints)
    disclosure_pct = round((disclosed / total) * 100.0, 1)

    if disclosed == 0:
        return {
            "total_postings": total,
            "disclosed_count": 0,
            "disclosure_rate_pct": 0.0,
            "currency": target_currency,
            "period": "annual",
            "median": None,
            "p25": None,
            "p75": None,
            "min": None,
            "max": None,
        }

    midpoints.sort()
    median_val = round(statistics.median(midpoints), 2)
    if disclosed >= 4:
        quartiles = statistics.quantiles(midpoints, n=4)
        p25, p75 = round(quartiles[0], 2), round(quartiles[2], 2)
    else:
        p25, p75 = round(midpoints[0], 2), round(midpoints[-1], 2)

    return {
        "total_postings": total,
        "disclosed_count": disclosed,
        "disclosure_rate_pct": disclosure_pct,
        "currency": target_currency,
        "period": "annual",
        "median": median_val,
        "p25": p25,
        "p75": p75,
        "min": round(midpoints[0], 2),
        "max": round(midpoints[-1], 2),
    }
