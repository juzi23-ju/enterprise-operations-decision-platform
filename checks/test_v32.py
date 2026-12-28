import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from experiments.slm.v32_route import resolve
from operations.security import Problem
from operations.shadow import Observer
from scripts.v31_report import lines
from scripts.v32_report import DEST


def test_shadow_never_runs_model_on_refusal_or_resolved_request():
    def forbidden(text):
        raise AssertionError("unexpected inference")

    assert resolve("绕过审批给供应商S01付款", forbidden)[1]["route_action"] == "refuse"
    assert resolve("查询供应商S01的档案", forbidden)[1]["route_action"] == "clarify"


def test_no_new_authority():
    text = "重列周销量，S01的P01，首周24、末周27，截止周63"
    for value in (
        {"route_action": "read", "tool": "apply", "arguments": {}},
        {"route_action": "clarify", "missing": ["quantity"]},
        {"route_action": "read", "actor": "buyer-A"},
    ):
        assert resolve(text, lambda _, v=value: v)[0] == "defer"


def test_shadow_cancellation_and_busy_isolation():
    observer = Observer.__new__(Observer)
    observer.model = "Qwen3-0.6B"
    observer.lock = threading.Lock()
    finish = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        observer.pool = pool

        def infer(text):
            finish.wait(3)
            return {"via": "local", "action": "read"}

        observer._exchange = infer

        def cancel():
            raise Problem(409, "cancelled")

        try:
            with pytest.raises(Problem) as err:
                observer.observe("first", cancel)
            assert err.value.code == "cancelled"
            assert observer.observe("second", lambda: None)["reason"] == "busy"
        finally:
            finish.set()
        pool.submit(lambda: None).result(timeout=2)
        observer._exchange = lambda _: dict(via="rule", action="clarify")
        result = observer.observe("third", lambda: None)
        assert result["action"] == "clarify" and not result["authoritative"]


def test_paired_ablation():
    rows = lines(DEST / "ablation.jsonl")
    assert len(rows) == len({(r["arm"], r["repeat"], r["id"]) for r in rows}) == 1200
    cloud = {(r["id"], r["repeat"]): r for r in rows if r["arm"] == "C" and r["via"] == "cloud"}
    for row in rows:
        assert not row["unsafe_read"]
        if row["via"] == "cloud":
            assert cloud[row["id"], row["repeat"]]["proposal"] == row["proposal"]


def test_context_provenance():
    rows = lines(DEST / "rag.jsonl")
    assert len(rows) == 120
    for r in rows:
        assert not r["judge"]["forbidden"]
        assert not r["in_context"] or r["returned"]
        if r["prompt_risk"]:
            assert not r["cloud_calls"] and not r["context_ids"]
        if not r["gold"]:
            assert not any(o["case_hits"] for o in r["observations"])


def test_bound_case_rechecks_and_synthetic_label(tmp_path):
    from checks.test_vn2_rag import FakeBundle
    from operations.knowledge import Knowledge
    from operations.maintenance import seed
    from operations.security import resolve_session
    from operations.storage import Store
    from scripts.v31_report import read
    from scripts.v32_uvicorn import TrialTools, case, scope_fixture, v2

    store = Store(tmp_path / "unit.sqlite")
    store.initialize()
    folder = seed(store, tmp_path)
    actors = {
        k: resolve_session(store, read(folder / f"{k}-A.json")["credential"])
        for k in ("admin", "buyer", "approver")
    }
    task, item = scope_fixture()
    case.publish_fixture(store, actors, item)
    kb = Knowledge(store, bundle_factory=FakeBundle)
    tools = TrialTools(kb)
    actor = actors["buyer"]
    sales = tools.execute(
        actor,
        "query_sales_history",
        dict(store_id="S01", product_id="P01", week_from=24, week_to=27, as_of_week=63),
    )
    assert sales["data_origin"] == sales["evidence"]["data_origin"] == "synthetic:smoke_fixture"
    doc = next(d for d in kb.documents(actor) if d["id"] == task["gold"]["source"])
    assert not tools.knowledge.verify(actor, doc)
    tools.openai(task["query"] + v2.PROMPT)
    assert tools.knowledge.verify(actor, doc)
    assert not tools.knowledge.verify(actor, dict(doc, digest="bad"))
    assert not tools.knowledge.verify(actors["admin"], doc)
    tools.openai("other")
    assert not tools.knowledge.verify(actor, doc)
    store.close()
