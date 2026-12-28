import httpx
import pytest

from scripts.bench_primary import distribution, measure, summarize


def test_percentiles_are_nearest_rank_and_failures_stay_in_denominator():
    assert distribution([]) is None
    assert distribution([i / 1000 for i in range(100, 0, -1)]) == {"p50": 50, "p95": 95, "p99": 99}
    stats = summarize([("ok", 0.03, 0.19), ("submit_429", None, None)], 2)
    assert stats["completed_per_second"] == 0.5
    assert stats["attempted"] == 2 and stats["completed"] == 1
    assert stats["failures"] == {"submit_429": 1}
    assert stats["terminal_ms"]["p99"] == 190


@pytest.mark.parametrize("status,expected", [(429, "submit_429"), (202, "incorrect_result")])
def test_wrong_answer_or_rejection_never_counts_as_success(status, expected):
    def fake(request):
        if request.method == "POST":
            return httpx.Response(status, json={"id": "fake"})
        return httpx.Response(
            200,
            json={
                "execution_engine": "aegis",
                "status": "completed",
                "result": {"answer": "incorrect"},
                "usage": {"tool_calls": 1},
            },
        )

    with httpx.Client(base_url="http://127.0.0.1", transport=httpx.MockTransport(fake)) as client:
        assert measure(client) == (expected, None, None)
