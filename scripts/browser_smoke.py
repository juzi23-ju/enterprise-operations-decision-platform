"""Real Edge E2E against a separately started local platform; no credential output."""

import argparse
import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8017")
    args = parser.parse_args()
    credentials = ROOT / "data/local/credentials"
    output = ROOT / "logs"
    output.mkdir(exist_ok=True)
    temporary = Path(os.getenv("OPS_BROWSER_TEMP_DIR", str(output / "browser-temp")))
    temporary.mkdir(parents=True, exist_ok=True)
    for name in ("TEMP", "TMP", "TMPDIR"):
        os.environ[name] = str(temporary)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 1000})
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(type(exc).__name__))
        page.goto(args.url)
        page.locator("#credential-file").set_input_files(credentials / "buyer-A.json")
        page.locator("#workspace").wait_for(state="visible")
        page.locator("#backend").select_option("reference")
        page.locator("#message").fill("独立审批为什么禁止自审？")
        page.locator("#send").click()
        page.locator("#run-meta").filter(has_text="completed").wait_for(timeout=20000)
        assert "APPROVAL" in page.locator("#messages").inner_text()
        page.locator('[data-panel="knowledge"]').click()
        page.locator("#query").fill("知识检索引用")
        page.locator("#search-form button").click()
        page.locator("#hits article").first.wait_for()
        page.locator('[data-panel="approvals"]').click()
        page.locator("#new-proposal").click()
        page.get_by_role("button", name="获取确认凭据").first.click()
        page.get_by_role("button", name="我确认此合成空操作并送审").first.click()
        page.locator("#proposals").filter(has_text="pending").wait_for()
        approver = browser.new_context(viewport={"width": 1440, "height": 1000})
        approval_page = approver.new_page()
        approval_page.goto(args.url)
        approval_page.locator("#credential-file").set_input_files(credentials / "approver-A.json")
        approval_page.locator("#workspace").wait_for(state="visible")
        approval_page.locator('[data-panel="approvals"]').click()
        approval_page.get_by_role("button", name="批准（仅模拟）").first.click()
        approval_page.locator("#proposals").filter(has_text="simulated").wait_for()
        page.locator('[data-panel="chat"]').click()
        (output / "platform-desktop.png").write_bytes(page.screenshot(full_page=True))
        page.set_viewport_size({"width": 390, "height": 844})
        (output / "platform-mobile.png").write_bytes(page.screenshot(full_page=True))
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
        assert not errors, "Browser JavaScript errors"
        (output / "browser-smoke.json").write_text(
            json.dumps(
                {
                    "status": "passed",
                    "browser": "system_edge",
                    "checks": [
                        "file_login",
                        "reference_sse",
                        "knowledge_search",
                        "ui_confirmation",
                        "independent_noop_approval",
                        "mobile_no_overflow",
                        "no_js_pageerrors",
                    ],
                    "data_origin": "synthetic:platform",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        browser.close()
    print("Browser smoke passed; screenshots in logs/")


if __name__ == "__main__":
    main()
