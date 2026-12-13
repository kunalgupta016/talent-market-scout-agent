"""LangChain @tool for fetching real job postings from public Jobs APIs."""

import os
from typing import Any

import requests
from langchain_core.tools import tool

from src.schemas import JobPosting
from src.tools.normalizer import COUNTRY_CURRENCY, parse_salary_string, strip_html

REQUEST_TIMEOUT = 15


def _fetch_adzuna(
    query: str,
    location: str,
    country_code: str,
    max_days_old: int,
    results_per_page: int,
    page: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Query the Adzuna Jobs API when credentials are configured."""
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        return [], []

    cc = country_code.lower() or "in"
    url = f"https://api.adzuna.com/v1/api/jobs/{cc}/search/{page}"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": query,
        "where": location,
        "max_days_old": max_days_old,
        "results_per_page": min(results_per_page, 50),
        "content-type": "application/json",
    }

    try:
        resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 429:
            return [], ["Adzuna API rate limit (429) hit."]
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        return [], [f"Adzuna API error: {exc}"]

    currency = COUNTRY_CURRENCY.get(cc, "USD")
    postings: list[dict[str, Any]] = []
    for item in data.get("results", []):
        s_min = item.get("salary_min")
        s_max = item.get("salary_max")
        # Adzuna occasionally returns hourly rates (< 250) even without flag
        if s_min is not None and s_min < 250:
            s_min *= 2080
        if s_max is not None and s_max < 250:
            s_max *= 2080

        posting = JobPosting(
            id=f"adzuna-{item.get('id', '')}",
            title=item.get("title", "Unknown Role"),
            company=(item.get("company") or {}).get("display_name", "Unknown"),
            location=(item.get("location") or {}).get("display_name", location),
            created_at=item.get("created"),
            description=strip_html(item.get("description", ""))[:1500],
            salary_min_annual=float(s_min) if s_min is not None else None,
            salary_max_annual=float(s_max) if s_max is not None else None,
            currency=currency,
            salary_is_predicted=bool(item.get("salary_is_predicted") == "1"),
            url=item.get("redirect_url"),
        )
        postings.append(posting.model_dump())

    return postings, []


def _fetch_remotive(query: str, location: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Query the free public Remotive API (no API key required)."""
    url = "https://remotive.com/api/remote-jobs"
    params = {"search": query, "limit": 50}
    try:
        resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 429:
            return [], ["Remotive API rate limit (429) hit."]
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        return [], [f"Remotive API error: {exc}"]

    postings: list[dict[str, Any]] = []
    loc_lower = location.lower().strip()
    for item in data.get("jobs", []):
        cand_loc = item.get("candidate_required_location", "Worldwide")
        # Keep if location matches, or if job is Worldwide/Anywhere, or user asked for remote
        if (
            loc_lower
            and loc_lower not in ("remote", "worldwide", "anywhere")
            and loc_lower not in cand_loc.lower()
            and "worldwide" not in cand_loc.lower()
            and "anywhere" not in cand_loc.lower()
        ):
            continue

        s_min, s_max, curr = parse_salary_string(item.get("salary", ""), "USD")
        posting = JobPosting(
            id=f"remotive-{item.get('id', '')}",
            title=item.get("title", "Unknown Role"),
            company=item.get("company_name", "Unknown"),
            location=cand_loc,
            created_at=item.get("publication_date"),
            description=strip_html(item.get("description", ""))[:1500],
            salary_min_annual=s_min,
            salary_max_annual=s_max,
            currency=curr,
            salary_is_predicted=False,
            url=item.get("url"),
        )
        postings.append(posting.model_dump())

    return postings, []


def _fetch_themuse(query: str, location: str, page: int = 1) -> tuple[list[dict[str, Any]], list[str]]:
    """Query the free public The Muse Jobs API (no API key required)."""
    url = "https://www.themuse.com/api/public/jobs"
    params: dict[str, Any] = {"page": max(0, page - 1)}
    if location and location.lower() not in ("remote", "anywhere", "worldwide"):
        params["location"] = location

    try:
        resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 429:
            return [], ["The Muse API rate limit (429) hit."]
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        return [], [f"The Muse API error: {exc}"]

    query_tokens = [t for t in query.lower().split() if len(t) > 2]
    postings: list[dict[str, Any]] = []
    for item in data.get("results", []):
        title = item.get("name", "")
        desc = strip_html(item.get("contents", ""))
        haystack = f"{title} {desc[:400]}".lower()
        if query_tokens and not any(tok in haystack for tok in query_tokens):
            continue

        locs = ", ".join(l.get("name", "") for l in item.get("locations", [])) or location
        posting = JobPosting(
            id=f"themuse-{item.get('id', '')}",
            title=title or "Unknown Role",
            company=(item.get("company") or {}).get("name", "Unknown"),
            location=locs,
            created_at=item.get("publication_date"),
            description=desc[:1500],
            salary_min_annual=None,
            salary_max_annual=None,
            currency="USD",
            salary_is_predicted=False,
            url=(item.get("refs") or {}).get("landing_page"),
        )
        postings.append(posting.model_dump())

    return postings, []


def _fetch_arbeitnow(query: str, location: str, page: int = 1) -> tuple[list[dict[str, Any]], list[str]]:
    """Query the free public Arbeitnow Jobs API (no API key required)."""
    url = "https://www.arbeitnow.com/api/job-board-api"
    try:
        resp = requests.get(url, params={"page": page}, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 429:
            return [], ["Arbeitnow API rate limit (429) hit."]
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        return [], [f"Arbeitnow API error: {exc}"]

    query_tokens = [t for t in query.lower().split() if len(t) > 2]
    loc_lower = location.lower().strip()
    postings: list[dict[str, Any]] = []

    for item in data.get("data", []):
        title = item.get("title", "")
        desc = strip_html(item.get("description", ""))
        item_loc = item.get("location", "")
        is_remote = bool(item.get("remote"))

        haystack = f"{title} {desc[:400]}".lower()
        if query_tokens and not any(tok in haystack for tok in query_tokens):
            continue

        if (
            loc_lower
            and loc_lower not in ("remote", "worldwide", "anywhere")
            and loc_lower not in item_loc.lower()
            and not is_remote
        ):
            continue

        posting = JobPosting(
            id=f"arbeitnow-{item.get('slug', '')}",
            title=title or "Unknown Role",
            company=item.get("company_name", "Unknown"),
            location=item_loc or ("Remote" if is_remote else "Unknown"),
            created_at=str(item.get("created_at", "")),
            description=desc[:1500],
            salary_min_annual=None,
            salary_max_annual=None,
            currency="EUR",
            salary_is_predicted=False,
            url=item.get("url"),
        )
        postings.append(posting.model_dump())

    return postings, []


@tool
def search_jobs(
    query: str,
    location: str,
    country_code: str = "us",
    max_days_old: int = 30,
    results_per_page: int = 50,
    page: int = 1,
) -> dict[str, Any]:
    """Search real public job boards for open postings matching a role and location.

    Use this tool to gather job postings for market analysis. You can call it
    multiple times with different title variants or page numbers.

    Args:
        query: Job title or keywords, e.g., "Data Analyst" or "Software Engineer".
        location: City, state, country, or "Remote", e.g., "Bangalore" or "Austin, TX".
        country_code: 2-letter ISO country code (e.g., "in", "us", "gb", "de").
        max_days_old: Lookback window in days (1 to 90).
        results_per_page: Number of postings to request per page (up to 50).
        page: 1-based page number for pagination.

    Returns:
        A dict with keys: "source", "count", "postings" (list of normalized dicts), and "errors".
    """
    all_postings: list[dict[str, Any]] = []
    errors: list[str] = []
    sources_used: list[str] = []

    # 1. Try Adzuna first if credentials exist
    adzuna_posts, adzuna_errs = _fetch_adzuna(
        query, location, country_code, max_days_old, results_per_page, page
    )
    if adzuna_posts:
        sources_used.append("Adzuna")
        all_postings.extend(adzuna_posts)
    errors.extend(adzuna_errs)

    # 2. If Adzuna is not configured or returned too few, use free public no-key APIs
    if len(all_postings) < 10:
        muse_posts, muse_errs = _fetch_themuse(query, location, page)
        if muse_posts:
            sources_used.append("TheMuse")
            all_postings.extend(muse_posts)
        errors.extend(muse_errs)

        remotive_posts, remotive_errs = _fetch_remotive(query, location)
        if remotive_posts:
            sources_used.append("Remotive")
            all_postings.extend(remotive_posts)
        errors.extend(remotive_errs)

        arbeitnow_posts, arbeitnow_errs = _fetch_arbeitnow(query, location, page)
        if arbeitnow_posts:
            sources_used.append("Arbeitnow")
            all_postings.extend(arbeitnow_posts)
        errors.extend(arbeitnow_errs)

    return {
        "sources": sources_used or ["none"],
        "count": len(all_postings),
        "postings": all_postings,
        "errors": errors,
    }
