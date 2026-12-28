"""Isolated synthetic Edge test. No service, old DB or model connection required."""

import json
import socket
import threading
import time

import pytest
import uvicorn

from operations import providers
from operations.main import create_app
from operations.security import issue_session
from operations.vn2_domain import Vn2Domain
from scripts.run_vn2_smoke import FixtureRepository


@pytest.mark.e2e
def test_three_party_browser(store, tmp_path, monkeypatch):
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("VN2_EXECUTION_ENABLED", "1")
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
            app.state.tools._vn2 = Vn2Domain(FixtureRepository())

            def scripted_preview(message, observations):
                if observations:
                    return {"answer": "synthetic 补货预览", "calls": []}
                return {
                    "calls": [
                        {
                            "name": "prepare_replenishment_plan",
                            "arguments": {"state_version": "derived-asof-110"},
                        }
                    ]
                }

            monkeypatch.setattr(providers, "reference", scripted_preview)
            with sync_playwright() as pw:
                browser = pw.chromium.launch(channel="msedge", headless=True)
                errors = []

                def login(name, width=1280):
                    p = browser.new_page(viewport={"width": width, "height": 900})
                    p.set_default_timeout(5000)
                    p.on("pageerror", lambda e: errors.append(type(e).__name__))
                    p.goto(url)
                    p.locator("#credential-file").set_input_files(
                        {
                            "name": "demo.json",
                            "mimeType": "application/json",
                            "buffer": json.dumps(
                                {"credential": issue_session(store, name)}
                            ).encode(),
                        }
                    )
                    p.locator("#workspace").wait_for()
                    p.locator("[data-panel=approvals]").click()
                    expect(p.locator("#vn-mode")).to_contain_text("已开启")
                    return p

                buyer = login("buyer")

                expect(buyer.locator("#vn-overview")).to_contain_text("补货决策概览")
                buyer.locator("#vn-policy-compare").click()
                expect(buyer.locator("#vn-policy-results")).to_contain_text("同窗策略对照")
                expect(buyer.locator("#vn-policy-results")).to_contain_text(
                    "synthetic:smoke_fixture"
                )
                expect(buyer.locator("#vn-policy-results")).to_contain_text("满足率差")
                expect(buyer.locator(".vn-chart meter")).to_have_count(4)
                expect(buyer.locator(".vn-risks")).to_contain_text("策略风险提示")
                buyer.locator("#vn-create").click()
                expect(buyer.locator("#vn-detail")).to_contain_text("30.25 EUR")
                buyer.get_by_text("确认金额并送审").click()
                expect(buyer.locator("#vn-detail")).to_contain_text("待独立审批")
                expect(buyer.locator("#vn-detail button")).to_have_count(0)
                reviewer = login("approver", 390)
                reviewer.locator(".vn-row").first.click()
                reviewer.get_by_text("批准并预留模拟预算").click()
                expect(reviewer.locator("#vn-detail")).to_contain_text("待第三人执行")
                expect(reviewer.locator("#vn-detail button")).to_have_count(0)
                assert reviewer.evaluate("document.documentElement.scrollWidth<=innerWidth")
                admin = login("admin")
                admin.locator(".vn-row").first.click()
                admin.get_by_text("执行合成补货").click()
                expect(admin.locator("#vn-detail")).to_contain_text("模拟结算 30.25 EUR")

                expect(admin.locator(".vn-review")).to_contain_text("决策回执与效果复盘")
                expect(admin.locator(".vn-review")).to_contain_text("金额差 0.00 EUR")
                expect(admin.locator(".vn-review")).to_contain_text("假设每行需求 8 件")
                expect(admin.locator(".vn-review")).to_contain_text("情景损失与订单金额分开计算")
                admin.locator("#vn-detail summary").click()
                expect(admin.locator("#vn-detail details")).to_contain_text(
                    "vn2.execution.simulated"
                )
                buyer.locator("#vn-refresh").click()
                expect(buyer.locator("#vn-overview")).to_contain_text("模拟完成 1")
                expect(buyer.locator("#vn-detail")).to_contain_text("第 111 周到货")
                expect(login("other").locator("#vn-list")).to_contain_text("暂无")
                buyer.get_by_text("标记有用并创建合成案例").click()
                expect(buyer.locator("#case-items")).to_contain_text("待审核")
                reviewer.locator("[data-panel=feedback]").click()
                reviewer.locator("#case-items").get_by_text("审核通过").click()
                reviewer.get_by_text("验证配对证据").click()
                expect(reviewer.locator("#case-items")).to_contain_text("待发布")
                admin.locator("[data-panel=feedback]").click()
                admin.get_by_text("发布合成案例到知识库").click()
                admin.get_by_text("查看知识引用").click()
                expect(admin.locator("#notice")).to_contain_text("已检索到")
                admin.once("dialog", lambda dialog: dialog.accept("结束合成演示"))
                admin.get_by_text("撤销案例").click()
                expect(admin.locator("#case-items")).to_contain_text("已撤销")
                reviewer.locator("[data-panel=approvals]").click()
                buyer.locator("[data-panel=chat]").click()
                buyer.locator("#backend").select_option("reference")
                buyer.locator("#message").fill("合成补货预览")
                buyer.locator("#send").click()
                expect(buyer.locator("#run-meta")).to_contain_text("completed")
                buyer.locator("[data-panel=approvals]").click()
                expect(buyer.locator("#vn-plan")).to_contain_text("展示 2 / 2 行")
                buyer.locator("#vn-plan button").click()
                buyer.get_by_text("确认金额并送审").click()
                expect(buyer.locator("#vn-detail")).to_contain_text("待独立审批")
                reviewer.locator("#vn-refresh").click()
                expect(reviewer.locator(".vn-row")).to_have_count(2)
                reviewer.locator(".vn-row").first.click()
                reviewer.get_by_text("拒绝提案").click()
                expect(reviewer.locator("#vn-detail")).to_contain_text("已拒绝")
                monkeypatch.delenv("VN2_EXECUTION_ENABLED")
                buyer.locator("#vn-refresh").click()
                expect(buyer.locator("#vn-mode")).to_contain_text("已关闭")
                expect(buyer.locator("#vn-create")).to_be_hidden()
                assert not errors
                browser.close()
        finally:
            server.should_exit = True
            thread.join(timeout=5)
