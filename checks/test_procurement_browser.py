"""Isolated synthetic browser E2E for the read-only procurement panel (P11).

Uses the same isolated Edge mode as ``test_vn2_browser``: temporary store, local
executor, msedge headless and ``issue_session`` login. No old DB, real model or
VN2 write path is touched (VN2_EXECUTION_ENABLED stays unset); procurement is
read-only and must stay isolated from VN2 panel state.
"""

from __future__ import annotations

import json
import re
import socket
import threading
import time

import pytest
import uvicorn

from operations.main import create_app
from operations.security import issue_session

MONEY_RE = re.compile(r"^\d+\.\d{2}$")
STRATEGY_NAMES = ("最低单价", "最快交付", "历史稳定", "多约束拆单")
TABLES = ("runs", "proposals", "vn2_proposals", "audit", "conversations", "feedback")


def _table_counts(store):
    with store.connect() as db:
        return {
            table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in TABLES
        }


@pytest.mark.e2e
def test_procurement_browser_readonly_isolation(store, tmp_path, monkeypatch):
    from playwright.sync_api import expect, sync_playwright

    # Procurement is read-only: keep the VN2 write path disabled.
    monkeypatch.delenv("VN2_EXECUTION_ENABLED", raising=False)
    for name in ("TEMP", "TMP", "TMPDIR"):
        monkeypatch.setenv(name, str(tmp_path))
    app = create_app(store=store, executor="local")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(0.05)
            assert server.started
            with sync_playwright() as pw:
                browser = pw.chromium.launch(channel="msedge", headless=True)
                page = browser.new_page(viewport={"width": 1280, "height": 900})
                page.set_default_timeout(8000)
                errors = []
                requests = []
                proc_responses = []
                page.on("pageerror", lambda e: errors.append(type(e).__name__))
                page.on("request", lambda r: requests.append((r.method, r.url)))
                page.on(
                    "response",
                    lambda r: (
                        proc_responses.append(r.status)
                        if r.url.endswith("/api/procurement/options")
                        else None
                    ),
                )

                def proc_requests(method=None):
                    return [
                        item
                        for item in requests
                        if "/api/procurement" in item[1] and (method is None or item[0] == method)
                    ]

                # 1. Unauthenticated click on the procurement panel is blocked, no request.
                page.goto(url)
                expect(page.locator("#login-box")).to_be_visible()
                expect(page.locator("#workspace")).to_be_hidden()
                page.locator("[data-panel=procurement]").click()
                expect(page.locator("#notice")).to_contain_text("请先登录")
                expect(page.locator("#workspace")).to_be_hidden()
                expect(page.locator("#panel-procurement")).to_be_hidden()
                assert proc_requests() == []

                # Login as synthetic buyer via credential file.
                page.locator("#credential-file").set_input_files(
                    {
                        "name": "demo.json",
                        "mimeType": "application/json",
                        "buffer": json.dumps(
                            {"credential": issue_session(store, "buyer")}
                        ).encode(),
                    }
                )
                page.locator("#workspace").wait_for(state="visible")
                expect(page.locator("#identity")).to_contain_text("buyer")
                assert proc_requests() == []

                # Establish baseline VN2 panel state (approvals) before touching procurement.
                page.locator("[data-panel=approvals]").click()
                expect(page.locator("#panel-approvals")).to_be_visible()
                expect(page.locator("#vn-mode")).to_contain_text("已关闭")
                expect(page.locator("#vn-list")).to_contain_text("暂无")
                vn_mode_before = page.locator("#vn-mode").text_content()
                vn_list_before = page.locator("#vn-list").text_content()

                # 2. Switch to procurement: synthetic labelling is visible.
                page.locator("[data-panel=procurement]").click()
                expect(page.locator("#panel-procurement")).to_be_visible()
                expect(page.locator("#proc-form")).to_be_visible()
                expect(page.locator("#proc-login-hint")).to_be_hidden()
                panel = page.locator("#panel-procurement")
                expect(panel.locator(".pill")).to_contain_text("synthetic:procurement_v1")
                expect(panel).to_contain_text("只读模拟")
                expect(panel).to_contain_text("不构成真实降本")
                expect(page.locator("#proc-origin")).to_contain_text("synthetic:procurement_v1")
                expect(page.locator("#proc-origin")).to_contain_text("仅只读计算")

                counts_before = _table_counts(store)

                # 3. Default demand -> four-strategy comparison + exclusions.
                page.locator("#proc-submit").click()
                expect(page.locator("#proc-summary")).to_contain_text("可行方案 4 个")
                expect(page.locator("#proc-summary")).to_contain_text("四个策略方案均可用")
                summary = page.locator("#proc-summary")
                expect(summary).to_contain_text("满足占比上限的策略 1 / 4")
                expect(summary).to_contain_text("多 371.09 EUR，交期延长 10 天")
                expect(page.locator("#proc-meta")).to_contain_text("P-BEV-001")
                expect(page.locator("#proc-meta")).to_contain_text("需求 500 件")
                expect(page.locator("#proc-meta")).to_contain_text("50000.00 EUR")
                expect(page.locator("#proc-meta")).to_contain_text("synthetic:procurement_v1")
                expect(page.locator("#proc-summary")).to_contain_text("writes=false")
                expect(page.locator("#proc-summary")).to_contain_text("preview_only=true")
                expect(page.locator("#proc-summary")).to_contain_text("不构成真实降本声明")
                expect(page.locator("#proc-table-wrap")).to_contain_text("总成本 EUR")
                expect(page.locator("#proc-table-wrap")).to_contain_text("39.82% / 40.00%")
                rows = page.locator("#proc-table-wrap tbody tr")
                expect(rows).to_have_count(4)
                strategy_texts = [rows.nth(i).locator("td").first.text_content() for i in range(4)]
                assert set(strategy_texts) == set(STRATEGY_NAMES)
                for i in range(4):
                    amount = rows.nth(i).locator("td").nth(2).text_content().strip()
                    assert MONEY_RE.fullmatch(amount), amount
                default_table_text = page.locator("#proc-table-wrap").text_content()
                expect(page.locator("#proc-excluded")).to_contain_text("不可行排除")
                expect(page.locator("#proc-excluded")).to_contain_text(
                    "供应商冻结 (supplier_frozen)"
                )
                expect(page.locator("#proc-excluded")).to_contain_text("报价过期 (quote_expired)")
                assert proc_responses == [200]

                # 4a. Tighten budget to infeasible -> explicit no_feasible_plan, no crash.
                page.locator("#proc-budget").fill("1.00")
                expect(summary).to_be_empty()
                expect(rows).to_have_count(0)
                page.locator("#proc-submit").click()
                expect(page.locator("#proc-summary")).to_contain_text("no_feasible_plan")
                expect(page.locator("#proc-summary")).to_contain_text("可行方案 0 个")
                expect(page.locator("#proc-summary")).to_contain_text("无可行方案")
                expect(page.locator("#proc-summary")).to_contain_text("无可行候选")
                expect(page.locator("#proc-meta")).to_contain_text("预算 1.00 EUR")
                expect(rows).to_have_count(0)
                expect(page.locator("#proc-excluded")).to_contain_text("超出预算 (over_budget)")
                expect(page.locator("#notice")).to_have_text("")

                # 4b. Restore budget and change quantity -> feasible result changes.
                page.locator("#proc-budget").fill("50000.00")
                page.locator("#proc-qty").fill("300")
                page.locator("#proc-submit").click()
                expect(page.locator("#proc-summary")).to_contain_text("可行方案 4 个")
                expect(page.locator("#proc-meta")).to_contain_text("需求 300 件")
                expect(rows).to_have_count(4)
                changed_table_text = page.locator("#proc-table-wrap").text_content()
                assert changed_table_text != default_table_text
                assert proc_responses == [200, 200, 200]
                expect(page.locator("#notice")).to_have_text("")

                # Procurement must not have touched VN2 DOM state or persisted tables.
                assert page.locator("#vn-mode").text_content() == vn_mode_before
                assert page.locator("#vn-list").text_content() == vn_list_before
                assert _table_counts(store) == counts_before
                assert not [
                    item
                    for item in requests
                    if "/api/vn2" in item[1] and item[0] not in ("GET", "HEAD", "OPTIONS")
                ]

                # 5. Switch back to VN2 panels and return; no cross-contamination.
                page.locator("[data-panel=approvals]").click()
                expect(page.locator("#panel-approvals")).to_be_visible()
                expect(page.locator("#vn-mode")).to_contain_text("已关闭")
                expect(page.locator("#vn-list")).to_contain_text("暂无")
                expect(page.locator("#vn-detail")).to_have_text("")
                expect(page.locator("#vn-plan")).to_have_text("")
                approvals_text = page.locator("#panel-approvals").text_content()
                for leaked in ("最低单价", "多约束拆单", "P-BEV-001", "synthetic:procurement_v1"):
                    assert leaked not in approvals_text

                page.locator("[data-panel=chat]").click()
                expect(page.locator("#panel-chat")).to_be_visible()
                chat_text = page.locator("#panel-chat").text_content()
                for leaked in ("最低单价", "多约束拆单", "P-BEV-001", "synthetic:procurement_v1"):
                    assert leaked not in chat_text

                page.locator("[data-panel=procurement]").click()
                expect(page.locator("#panel-procurement")).to_be_visible()
                expect(page.locator("#proc-meta")).to_contain_text("需求 300 件")
                expect(rows).to_have_count(4)
                assert page.locator("#proc-table-wrap").text_content() == changed_table_text
                assert page.locator("#vn-mode").text_content() == vn_mode_before
                assert page.locator("#vn-list").text_content() == vn_list_before
                assert len(proc_responses) == 3  # panel switches did not re-submit or refetch

                page.locator("#proc-qty").fill("500")
                page.locator("#proc-cap").fill("0.01")
                page.locator("#proc-submit").click()
                expect(summary).to_contain_text("没有满足占比上限的策略")
                expect(summary).not_to_contain_text("371.09 EUR")
                page.locator("#proc-cap").fill("1")
                page.locator("#proc-submit").click()
                expect(summary).to_contain_text("满足占比上限的策略 4 / 4")
                expect(summary).to_contain_text("无需增加模拟成本")
                page.locator("#proc-cap").fill("0.40")
                page.locator("#proc-submit").click()
                expect(summary).to_contain_text("多 371.09 EUR")
                assert _table_counts(store) == counts_before

                # 6. Screenshot proof.
                screenshot = tmp_path / "procurement-browser.png"
                page.screenshot(path=str(screenshot), full_page=True)
                assert screenshot.exists()
                assert screenshot.stat().st_size > 0
                assert screenshot.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
                assert not errors, errors
                browser.close()
        finally:
            server.should_exit = True
            thread.join(timeout=5)
