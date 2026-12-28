"""Real UI integration of the original Harness model module; no extra paid LLM request."""

import json
import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / "logs"
    temporary = Path(os.environ["OPS_BROWSER_TEMP_DIR"])
    temporary.mkdir(parents=True, exist_ok=True)
    for name in ("TEMP", "TMP", "TMPDIR"):
        os.environ[name] = str(temporary)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True)
        admin = browser.new_context(viewport={"width": 1440, "height": 1000})
        page = admin.new_page()
        errors = []
        page.on("pageerror", lambda _: errors.append("pageerror"))
        page.goto("http://127.0.0.1:8017/")
        page.locator("#credential-file").set_input_files(
            ROOT / "data/local/credentials/admin-A.json"
        )
        page.locator("#workspace").wait_for(state="visible")
        page.locator('[data-panel="settings"]').click()
        page.locator("#model-cards article").first.wait_for(timeout=20000)
        page.get_by_role("button", name="编辑连接").first.click()
        assert page.locator("#model-name-id").input_value() == "deepseek-v4.1-flash-1214"
        assert page.locator("#model-key-env").input_value() == "BAILIAN_API_KEY"
        page.locator("#model-name").fill("百炼 1214")
        page.get_by_role("button", name="保存模型连接", exact=True).click()
        try:
            page.locator("#notice").filter(has_text="模型连接已由 Aegis 保存").wait_for(
                timeout=20000
            )
        except Exception:
            print("Model form status:", page.locator("#notice").inner_text())
            print(
                "Form valid:",
                page.locator("#model-admin-form").evaluate("form=>form.checkValidity()"),
            )
            print("JavaScript errors:", len(errors))
            (output / "model-ui-failure.png").write_bytes(page.screenshot(full_page=True))
            raise
        page.locator("#model-default-backend").select_option("openai_compatible")
        page.get_by_role("button", name="保存默认绑定").click()
        page.locator("#notice").filter(has_text="模型绑定已保存").wait_for(timeout=20000)
        (output / "model-settings-desktop.png").write_bytes(page.screenshot(full_page=True))
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
        (output / "model-settings-mobile.png").write_bytes(page.screenshot(full_page=True))
        buyer = browser.new_context()
        user = buyer.new_page()
        user.goto("http://127.0.0.1:8017/")
        user.locator("#credential-file").set_input_files(
            ROOT / "data/local/credentials/buyer-A.json"
        )
        user.locator("#backend").locator('option[value="openai_compatible"]').wait_for(
            state="attached"
        )
        expect(user.locator("#backend")).to_have_value("openai_compatible", timeout=20000)
        assert user.locator("#model-admin-form").is_hidden()
        user.locator("#backend").select_option("reference")
        user.locator("#message").fill("echo synthetic model configuration UI")
        user.locator("#send").click()
        user.locator("#run-meta").filter(has_text="completed").wait_for(timeout=20000)
        assert not errors
        browser.close()
    (output / "model-browser-smoke.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "model_manager": "original_aegis_console",
                "model": "deepseek-v4.1-flash-1214",
                "checks": [
                    "admin_edit_save",
                    "environment_key_reference",
                    "default_model_binding",
                    "buyer_config_read_only",
                    "reference_dialogue",
                    "mobile_no_overflow",
                    "no_js_pageerror",
                ],
                "data_origin": "synthetic:model_configuration_ui",
                "paid_llm_calls": 0,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        "Model UI passed: original registry save/bind, environment reference, "
        "buyer defaults, mobile layout"
    )


if __name__ == "__main__":
    main()
