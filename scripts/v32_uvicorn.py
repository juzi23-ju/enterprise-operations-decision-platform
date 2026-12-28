"""Test-only launch of the normal ASGI app with synthetic sales and a metered provider."""

import json
import os
import threading
from contextvars import ContextVar
from pathlib import Path
from unittest.mock import patch

import uvicorn

from operations import providers
from operations.case_gate import CaseGate, CaseScope, _View, case_doc
from operations.security import Problem
from operations.tools import Tools
from operations.vn2_domain import Vn2Domain
from scripts.run_vn2_smoke import FixtureRepository
from scripts.v31_paired import Guard, case, configure, selected, v2


class SyntheticSales(Vn2Domain):
    def query_sales_history(self, actor, request):
        result = super().query_sales_history(actor, request)
        result["data_origin"] = result["evidence"]["data_origin"] = "synthetic:smoke_fixture"
        return result


def scope_fixture():
    cfg = selected(False)
    task = cfg["tasks"][0]
    item = next(x for x in cfg["cases"] if x["gold"]["source"] == task["gold"]["source"])
    return task, item


class TrialTools(Tools):
    """One isolated buyer and one server-fixed synthetic case scope."""

    def __init__(self, kb):
        self.gate = CaseGate(kb)
        self.bound = ContextVar("test_case_turn", default=False)
        self.task, item = scope_fixture()
        self.scope = CaseScope.model_validate(item["scope"])
        trial = self

        class RulesView(_View):
            def verify(self, actor, citation):
                identifier = citation.get("id", "") if isinstance(citation, dict) else ""
                if not case_doc(identifier):
                    return super().verify(actor, citation)
                return (
                    trial.bound.get()
                    and actor.tenant == "synthetic-A"
                    and actor.id == "buyer-A"
                    and actor.role == "buyer"
                    and identifier in trial.gate.eligible(actor, trial.scope)
                    and kb.verify(actor, citation)
                )

        rules = RulesView(kb, lambda doc: not case_doc(doc["id"]), self.gate._bundle)
        super().__init__(rules, vn2=SyntheticSales(FixtureRepository(tenant="synthetic-A")))

    def openai(self, message=None):
        self.bound.set(message == self.task["query"] + v2.PROMPT)
        return super().openai(message)

    def execute(self, actor, name, arguments):
        if name != "search_knowledge" or not self.bound.get():
            return super().execute(actor, name, arguments)
        if actor.tenant != "synthetic-A" or actor.id != "buyer-A" or actor.role != "buyer":
            raise Problem(403, "outside_case_trial")
        from operations.security import reject_secrets

        reject_secrets(arguments)
        self.entries[name][0].model_validate(arguments)
        result = self.gate.search(actor, self.task["query"], self.scope, "rerank", 3)
        degraded = result["case_degraded"] or result["rules"]["degraded"]
        hits = [] if degraded else (result["cases"] + case.confident(result["rules"]))[:3]
        return dict(
            hits=hits,
            degraded=degraded,
            abstain=not hits,
            evidence_only=True,
            candidate_only=True,
            decision_authority="none",
        )


def launch():
    local = Path(os.environ["OPS_LOCAL_DIR"]).resolve()
    if (
        local.parent != Path("logs").resolve()
        or not local.name.startswith("v32-stack-")
        or os.environ.get("VN2_EXECUTION_ENABLED") != "0"
    ):
        raise RuntimeError("Isolated test directory required")
    with patch("operations.main.Tools", TrialTools):
        if os.getenv("V32_METERED") != "1":
            uvicorn.main()
            return
        configure()
        allowed = set(json.loads((local / "allowed.json").read_text("utf8")))
        lock = threading.Lock()
        with (local / "ledger.jsonl").open("x", encoding="utf8") as f:
            guard = Guard(f, providers.cloud, limit=240000)

            def metered(messages, *args, **kwargs):
                requests = [m["content"] for m in messages if m["role"] == "user"]
                if len(requests) != 1 or requests[0] not in allowed:
                    raise Problem(403, "outside_synthetic_trial")
                with lock:
                    return guard(messages, *args, **kwargs)

            with patch.object(providers, "cloud", metered):
                uvicorn.main()


if __name__ == "__main__":
    launch()
