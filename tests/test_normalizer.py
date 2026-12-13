"""Unit tests for salary parsing, deduplication, and compensation statistics."""

from src.schemas import JobPosting
from src.tools.normalizer import (
    compute_compensation_stats,
    deduplicate_postings,
    parse_salary_string,
    strip_html,
)


def test_strip_html():
    raw = "<p>We need <b>Python</b> &amp; SQL.</p>"
    assert strip_html(raw) == "We need Python & SQL."


def test_parse_salary_hourly_and_annual():
    s_min, s_max, curr = parse_salary_string("$50 - $70 / hr")
    assert curr == "USD"
    assert s_min == 50 * 2080
    assert s_max == 70 * 2080

    k_min, k_max, k_curr = parse_salary_string("$120k - $150k")
    assert k_curr == "USD"
    assert k_min == 120_000
    assert k_max == 150_000


def test_deduplicate_postings():
    p1 = JobPosting(id="1", title="Data Analyst", company="Acme", location="Bangalore")
    p2 = JobPosting(id="1", title="Data Analyst", company="Acme", location="Bangalore")
    p3 = JobPosting(id="2", title="data analyst", company="acme ", location="bangalore")
    p4 = JobPosting(id="3", title="Senior Data Analyst", company="Beta", location="Bangalore")

    res = deduplicate_postings([p1, p2, p3, p4])
    assert len(res) == 2
    assert [p.id for p in res] == ["1", "3"]


def test_compute_compensation_stats():
    postings = [
        JobPosting(id="1", title="A", salary_min_annual=80_000, salary_max_annual=100_000, currency="USD"),
        JobPosting(id="2", title="B", salary_min_annual=100_000, salary_max_annual=120_000, currency="USD"),
        JobPosting(id="3", title="C", salary_min_annual=120_000, salary_max_annual=140_000, currency="USD"),
        JobPosting(id="4", title="D", salary_min_annual=140_000, salary_max_annual=160_000, currency="USD"),
        JobPosting(id="5", title="E"),  # Missing salary
    ]
    stats = compute_compensation_stats(postings, target_currency="USD")
    assert stats["total_postings"] == 5
    assert stats["disclosed_count"] == 4
    assert stats["disclosure_rate_pct"] == 80.0
    assert stats["median"] == 120_000.0
    assert stats["p25"] is not None and stats["p75"] is not None
