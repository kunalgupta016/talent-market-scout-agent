"""Unit tests for LangGraph routing decisions and graph compilation."""

from langgraph.types import Send

from src.config import BATCH_SIZE, MAX_SEARCH_RETRIES, MIN_POSTINGS_THRESHOLD
from src.graph import build_graph, route_after_fetch, route_after_intake
from src.schemas import HiringRequest, JobPosting


def test_route_after_intake():
    assert route_after_intake({"is_clear": False}) == "clarify"
    assert route_after_intake({"is_clear": True}) == "plan_search"


def test_route_after_fetch_retries_then_proceeds():
    req = HiringRequest(role="Data Analyst", location="Bangalore", currency="INR")
    few_postings = [JobPosting(id=str(i), title="Data Analyst") for i in range(MIN_POSTINGS_THRESHOLD - 1)]

    # Should broaden when below threshold and retries < MAX_SEARCH_RETRIES
    assert (
        route_after_fetch({"postings": few_postings, "retry_count": 0, "hiring_request": req})
        == "broaden_search"
    )
    assert (
        route_after_fetch({"postings": few_postings, "retry_count": 1, "hiring_request": req})
        == "broaden_search"
    )

    # At MAX_SEARCH_RETRIES (2), must proceed to analyse_batch even if postings are still few
    res = route_after_fetch(
        {"postings": few_postings, "retry_count": MAX_SEARCH_RETRIES, "hiring_request": req}
    )
    assert isinstance(res, list)
    assert all(isinstance(s, Send) and s.node == "analyse_batch" for s in res)


def test_route_after_fetch_large_batch_split():
    req = HiringRequest(role="Software Engineer", location="Austin, TX", currency="USD")
    # 210 postings (> 200 requirement) should split into ceil(210 / 50) = 5 Send branches
    many_postings = [JobPosting(id=str(i), title="Software Engineer") for i in range(210)]
    res = route_after_fetch({"postings": many_postings, "retry_count": 0, "hiring_request": req})

    expected_batches = (210 + BATCH_SIZE - 1) // BATCH_SIZE
    assert isinstance(res, list)
    assert len(res) == expected_batches
    assert all(isinstance(s, Send) and s.node == "analyse_batch" for s in res)


def test_graph_compiles():
    graph = build_graph()
    assert graph is not None
