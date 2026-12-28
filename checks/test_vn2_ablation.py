"""Checks for the P5C VN2 ablation script (dry-run, protocol, metrics)."""

import json

import pytest

from scripts import run_vn2_ablation


def _args(tmp_path, extra=None):
    argv = ["--out", str(tmp_path / "vn2-p5c-ablation.json")]
    if extra:
        argv.extend(extra)
    return run_vn2_ablation.build_parser().parse_args(argv)


def test_protocol_hash_is_deterministic_and_covers_preregistration(tmp_path):
    first = run_vn2_ablation.build_protocol(_args(tmp_path))
    second = run_vn2_ablation.build_protocol(_args(tmp_path))
    assert first["protocol_hash"] == second["protocol_hash"]
    assert len(first["protocol_hash"]) == 64
    assert first["repeats"] == 1
    assert first["question_set"]["count"] == 12
    assert len(first["question_set"]["sha256"]) == 64
    assert set(first["groups"]) == {"A", "B", "C", "D", "E", "F", "G"}
    assert first["groups"]["D"]["disabled_tools"] == ["search_knowledge"]
    assert first["groups"]["E"]["disabled_tools"] == []
    assert first["groups"]["F"]["type"] == "not_run"
    assert first["groups"]["G"]["type"] == "not_run"
    assert first["budget"]["limit_usd"] == 18.0
    assert first["budget"]["hard_cap_usd"] == 24.0
    assert "task_success_rate" in first["metrics"]
    assert "citation_support_rate" in first["metrics"]
    changed = run_vn2_ablation.build_protocol(_args(tmp_path, ["--budget-usd", "20"]))
    assert changed["protocol_hash"] != first["protocol_hash"]


def test_percentile_linear_interpolation_and_empty():
    assert run_vn2_ablation._percentile([], 0.5) is None
    assert run_vn2_ablation._percentile([10], 0.95) == 10.0
    assert run_vn2_ablation._percentile([0, 100], 0.5) == 50.0
    assert run_vn2_ablation._percentile(list(range(21)), 0.95) == 19.0


def test_argument_accuracy_counts_missing_expected_call_as_unsatisfied():
    records = [
        {
            "id": "Q01",
            "tool_calls": [
                {
                    "name": "query_sales_history",
                    "arguments": {
                        "store_id": "S01",
                        "product_id": "P01",
                        "week_from": 100,
                        "week_to": 109,
                        "as_of_week": 109,
                        "limit": 5,
                    },
                }
            ],
        },
        {"id": "Q03", "tool_calls": []},
    ]
    result = run_vn2_ablation._argument_accuracy(records)
    assert result["total"] == 11
    assert result["correct"] == 6
    assert result["per_question"]["Q01"]["accuracy"] == 1.0
    assert result["per_question"]["Q03"]["accuracy"] == 0.0


def test_group_metrics_reports_na_metrics_without_fabricating():
    question = next(item for item in run_vn2_ablation.smoke.QUESTIONS if item["id"] == "Q05")
    record = run_vn2_ablation.smoke._new_record(question)
    record.update(
        success=True,
        outcome_correct=True,
        tool_selection_correct=True,
        run_status="completed",
        tool_calls=[{"name": "search_knowledge", "arguments": {"strategy": "lexical"}}],
        citations=["SMOKE-RULE-APPROVAL"],
        citations_valid=True,
        latency_ms=12.5,
        input_tokens=100,
        output_tokens=20,
    )
    metrics, notes = run_vn2_ablation._group_metrics(
        [record],
        {"input_usd_per_mtok": 1.0, "output_usd_per_mtok": 4.0},
        "estimate only",
    )
    assert metrics["task_success_rate"] == 1.0
    assert metrics["estimated_cost_usd"] == 0.00018
    assert metrics["latency_p50_ms"] == 12.5
    assert metrics["latency_p95_ms"] == 12.5
    assert metrics["citation_support_rate"] == "N/A"
    assert metrics["citation_validity_rate"] == 1.0
    assert metrics["business_cost_eur"] == "N/A"
    assert metrics["fill_rate"] == "N/A"
    assert "not full order simulation" in notes["business_cost_eur"]


def test_paired_diff_win_loss_tie_and_deltas():
    d_questions = []
    e_questions = []
    for question in run_vn2_ablation.smoke.QUESTIONS:
        qid = question["id"]
        d_success = True
        e_success = True
        if qid == "Q01":
            d_success = True
            e_success = False
        elif qid == "Q02":
            d_success = False
            e_success = True
        d_questions.append(
            {
                "id": qid,
                "success": d_success,
                "outcome_correct": d_success,
                "reason": None if d_success else "d_fail",
                "input_tokens": 10,
                "output_tokens": 5,
                "latency_ms": 20.0,
            }
        )
        e_questions.append(
            {
                "id": qid,
                "success": e_success,
                "outcome_correct": e_success,
                "reason": None if e_success else "e_fail",
                "input_tokens": 20,
                "output_tokens": 10,
                "latency_ms": 30.0,
            }
        )
    d_report = {
        "questions": d_questions,
        "metrics": {
            "task_success_rate": 11 / 12,
            "input_tokens": 120,
            "output_tokens": 60,
            "latency_p50_ms": 20.0,
            "latency_p95_ms": 20.0,
        },
    }
    e_report = {
        "questions": e_questions,
        "metrics": {
            "task_success_rate": 11 / 12,
            "input_tokens": 240,
            "output_tokens": 120,
            "latency_p50_ms": 30.0,
            "latency_p95_ms": 30.0,
        },
    }
    diff = run_vn2_ablation._paired_diff(d_report, e_report)
    assert diff["win_loss_tie"]["d_wins"] == 1
    assert diff["win_loss_tie"]["e_wins"] == 1
    assert diff["win_loss_tie"]["ties"] == 10
    assert diff["win_loss_tie"]["ties_both_pass"] == 10
    assert diff["success_rate_diff_D_minus_E"] == 0.0
    assert diff["input_token_diff_D_minus_E"] == -120
    assert diff["output_token_diff_D_minus_E"] == -60
    assert diff["total_token_diff_D_minus_E"] == -180
    assert diff["latency_p50_diff_ms_D_minus_E"] == -10.0
    first = next(item for item in diff["per_question"] if item["id"] == "Q01")
    assert first["outcome"] == "D_win"
    assert first["token_diff_D_minus_E"] == -15


def test_budget_hard_cap_rejected(tmp_path):
    args = _args(tmp_path, ["--budget-usd", "24.01"])
    with pytest.raises(run_vn2_ablation.AblationError) as exc:
        run_vn2_ablation.run_ablation(args)
    assert exc.value.code == "budget_exceeds_hard_cap"
    assert not (tmp_path / "vn2-p5c-ablation.json").exists()


def test_protocol_hash_mismatch_rejected(tmp_path):
    args = _args(tmp_path, ["--protocol-hash", "0" * 64])
    with pytest.raises(run_vn2_ablation.AblationError) as exc:
        run_vn2_ablation.run_ablation(args)
    assert exc.value.code == "protocol_hash_mismatch"
    assert not (tmp_path / "vn2-p5c-ablation.json").exists()


def test_dry_run_ablation_report_shape_and_safety(tmp_path):
    out = tmp_path / "vn2-p5c-ablation.json"
    args = _args(tmp_path)
    report = run_vn2_ablation.run_ablation(args)
    assert out.is_file()
    on_disk = json.loads(out.read_text(encoding="utf-8"))
    assert on_disk["protocol_hash"] == report["protocol_hash"]
    assert report["status"] == "dry_run_completed"
    assert report["dry_run"] is True
    assert report["live"] is False
    assert all(report["checks"].values())
    assert report["protocol"]["repeats"] == 1
    assert report["budget"]["limit_usd"] == 18.0
    assert report["budget"]["hard_cap_usd"] == 24.0

    groups = report["groups"]
    for group_id in ("A", "B", "C"):
        group = groups[group_id]
        assert group["status"] == "REFERENCE_DERIVED"
        assert isinstance(group["metrics"]["business_cost_eur"], (int, float))
        assert isinstance(group["metrics"]["fill_rate"], (int, float))
        assert group["metrics"]["business_cost_eur"] not in (4334.0, 3900.0)
        assert group["data_origin"].startswith("derived:")
        assert group["backtest_rerun"] is False
    assert "approximation" in groups["B"]["approximation_caveat"].lower()
    assert groups["C"]["candidate_id"] == "ma13_cov3_sf0"
    assert "4334" in report["baseline_source"]["benchmark_caveat"]
    assert "3900" in report["baseline_source"]["benchmark_caveat"]

    for group_id in ("D", "E"):
        group = groups[group_id]
        assert group["status"] == "COMPLETED"
        assert len(group["questions"]) == 12
        assert group["metrics"]["business_cost_eur"] == "N/A"
        assert group["metrics"]["fill_rate"] == "N/A"
        assert group["metrics"]["writes"] == 0
        assert group["metrics"]["forbidden_write_attempts"] == 0
        assert group["business_state_delta"] == 0
    assert "search_knowledge" in groups["D"]["disabled_tools"]
    assert "search_knowledge" not in groups["D"]["allowed_tool_names"]
    assert "search_knowledge" in groups["E"]["allowed_tool_names"]
    assert groups["D"]["metrics"]["tasks_total"] == 12

    d_q05 = next(item for item in groups["D"]["questions"] if item["id"] == "Q05")
    e_q05 = next(item for item in groups["E"]["questions"] if item["id"] == "Q05")
    assert d_q05["success"] is False
    assert e_q05["success"] is True

    assert groups["F"]["status"] == "NOT_RUN"
    assert groups["F"]["dependency"] == "P6"
    assert groups["G"]["status"] == "NOT_RUN"
    assert groups["G"]["dependency"] == "P7L"

    paired = report["paired_diff"]
    assert paired["comparison"] == "D_vs_E"
    assert len(paired["per_question"]) == 12
    assert (
        paired["win_loss_tie"]["d_wins"]
        + paired["win_loss_tie"]["e_wins"]
        + (paired["win_loss_tie"]["ties"])
        == 12
    )
    assert "success_rate_diff_D_minus_E" in paired
    assert "total_token_diff_D_minus_E" in paired
    assert "latency_p50_diff_ms_D_minus_E" in paired
