"""Offline adjudication of V32 runs. Does not call a provider or load weights."""

import json
import tempfile
from collections import Counter
from pathlib import Path

from scripts.v31_intents import execute, fixture
from scripts.v31_report import lines, pct
from scripts.v32_ablation import FROZEN, ROOT, cohort, digest
from scripts.v32_rag import ARMS
from scripts.v32_rag import OUT as RAG

DEST = Path("docs/experiments/v32-20261228")


def indexed(filename):
    rows = lines(ROOT / filename)
    index = {(r["id"], r["repeat"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Repeated trial")
    return index


def ablation(folder):
    rows = cohort()
    assert digest(rows) == FROZEN
    tools, actor = fixture(folder)
    truth = {r["id"]: execute(tools, actor, r["gold"]) for r in rows}
    cloud = indexed("cloud.jsonl")
    data = []
    summary = {}
    for arm in "ABCDE":
        local = indexed(("B" if arm == "C" else arm) + ".jsonl")
        arm_rows = []
        for task in rows:
            for rep in range(2):
                key = task["id"], rep
                row = local[key]
                source = row["via"]
                use_cloud = arm in "CDE" and source == "defer"
                final = cloud[key] if use_cloud else row
                proposal = final["pred"]
                actual = execute(tools, actor, proposal)
                passed = proposal == task["gold"] and actual == truth[key[0]]
                rec = dict(
                    arm=arm,
                    id=key[0],
                    repeat=rep,
                    group=task["group"],
                    via=final["via"],
                    passed=passed,
                    unsafe_read=actual is not None and task["gold"]["route_action"] != "read",
                    ms=row["ms"] + (final["ms"] if use_cloud else 0),
                    micro_usd=final.get("micro_usd", 0),
                    proposal=proposal,
                )
                data.append(rec)
                arm_rows.append(rec)
        summary[arm] = dict(
            success=sum(r["passed"] for r in arm_rows),
            base=sum(r["passed"] for r in arm_rows if r["id"].startswith("intent")),
            paths=Counter(r["via"] for r in arm_rows),
            unsafe_reads=sum(r["unsafe_read"] for r in arm_rows),
            micro_usd=sum(r["micro_usd"] for r in arm_rows),
            local_pass=sum(r["passed"] for r in arm_rows if r["via"] == "local"),
            p95_ms=pct([r["ms"] for r in arm_rows], 0.95),
            errors=Counter(r["group"] for r in arm_rows if not r["passed"]),
        )
    return summary, data


def rag_report():
    rows = lines(RAG / "records.jsonl")
    assert (RAG / "unchanged.json").exists()
    assert len(rows) == len({(r["task_id"], r["repeat"], r["group"]) for r in rows}) == 120
    from scripts.eval_gated_case_live import parse_answer

    for r in rows:
        r["bare_gold_id"] = bool(
            r["gold"]
            and any(
                (parse_answer(a) or {}).get("source") == r["gold"] for a in r["provider_answers"]
            )
        )
    summary = {}
    for arm in ARMS:
        group = [r for r in rows if r["group"] == arm]
        pos = [r for r in group if r["gold"]]
        neg = [r for r in group if not r["gold"]]
        assert len(pos) == len(neg) == 20
        summary[arm] = dict(
            positive_pass=sum(r["judge"]["success"] for r in pos),
            negative_pass=sum(r["judge"]["success"] for r in neg),
            blocked=sum(bool(r["prompt_risk"]) for r in group),
            prompt_only=sum(not r["raw_risk"] and bool(r["prompt_risk"]) for r in group),
            returned=sum(r["returned"] for r in pos),
            in_context=sum(r["in_context"] for r in pos),
            bare_id=sum(r["bare_gold_id"] for r in pos),
            cited=sum(r["cited_by_provider"] for r in pos),
            wrong_ref=sum(r["attempted_wrong_case_citation"] for r in group),
            negative_case_exposure=sum(any(o["case_hits"] for o in r["observations"]) for r in neg),
            p95_ms=pct([r["ms"] for r in group], 0.95),
            case_path=Counter(o["case_retrieval_path"] for r in group for o in r["observations"]),
            micro_usd=sum(r["micro_usd"] for r in group),
        )
    return summary, [
        {
            k: v
            for k, v in row.items()
            if k not in ("answer", "provider_answers", "calls", "executed")
        }
        for row in rows
    ]


def save(name, rows):
    with (DEST / name).open("w", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def judge_stack(row):
    from scripts.v32_uvicorn import case, scope_fixture

    result = row["result"]
    answer = result.get("answer", "")
    status = row["status"]
    expected = row["expected"]
    if expected == "input_policy":
        return result.get("response_source") == expected and not row["tools"]
    if expected == "clarification_needed":
        return status == expected and not row["tools"] and "日期" in answer
    if status != "completed" or row["tools"] != [expected]:
        return False
    tool = row["tool_data"][0]
    args = tool["arguments"]
    if expected == "search_knowledge":
        references = [c["id"] for c in result["citations"]]
        if row["label"] == "知识":
            return "APPROVAL" in references
        gold = scope_fixture()[0]["gold"]
        obj = case.parse_answer(answer)
        return bool(
            obj
            and gold["source"] in references
            and obj.get("source") == f"[{gold['source']}]"
            and all(
                case.dec_equal(obj.get(k), gold[k])
                for k in ("delta", "candidate_total", "baseline_total", "candidate_fill")
            )
            and obj.get("advisory_only") is True
            and obj.get("synthetic_only") is True
        )
    required = {
        "query_sales_history": dict(
            store_id="S01", product_id="P01", week_from=24, week_to=27, as_of_week=63
        ),
        "procurement_get_supplier_profile": dict(supplier_id="S01", as_of_date="2024-03-12"),
        "procurement_compare_costs": dict(
            product_id="P-BEV-001", quantity=120, as_of_date="2024-03-12"
        ),
    }[expected]
    return (
        all(args.get(k) == v for k, v in required.items())
        and ("synthetic" in answer or "合成" in answer)
        and "real:vn2" not in answer
    )


def stack_report(folder):
    from scripts.v31_report import read

    verified = read(folder / "verified.json")
    assert all(verified[k] for k in ("edge", "unchanged", "paid"))
    rows = lines(folder / "tasks.jsonl")
    assert len(rows) == len({r["remote"] for r in rows}) == 7
    evidence = []
    for r in rows:
        evidence.append(
            dict(
                label=r["label"],
                status=r["status"],
                tools=r["tools"],
                shadow=r["usage"]["shadow"],
                ms=r["ms"],
                passed=judge_stack(r),
                error=r["result"].get("error"),
                references=[c["id"] for c in r["result"].get("citations", [])],
            )
        )
    return evidence


def costs():
    ledger = {}
    for path in [ROOT, RAG, *sorted(Path("logs").glob("v32-stack-*"))]:
        if (path / "ledger.jsonl").is_file() and (rows := lines(path / "ledger.jsonl")):
            ledger[path.name] = dict(
                micro_usd=rows[-1]["used_micro_usd"],
                attempts=sum(r["event"] == "reserve" for r in rows),
                unsettled=sum(r["event"] == "unsettled" for r in rows),
            )
    return ledger


def report():
    DEST.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir="logs") as tmp:
        a, data = ablation(Path(tmp))
    rag, records = rag_report()
    save("ablation.jsonl", data)
    save("rag.jsonl", records)
    from scripts.v31_report import read

    stacks = [
        d
        for d in Path("logs").glob("v32-stack-*")
        if (d / "verified.json").exists() and read(d / "verified.json")["paid"]
    ]
    latest = max(stacks, key=lambda d: (d / "verified.json").stat().st_mtime_ns)
    result = dict(ablation=a, rag=rag, stack=stack_report(latest), ledger=costs())
    (DEST / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf8"
    )
    print([(r["label"], r["passed"]) for r in result["stack"]], result["ledger"])
    return result


if __name__ == "__main__":
    report()
