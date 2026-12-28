"""Compare matched loopback measurements without treating failed runs as successes."""

import json
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"


def compare(before, after):
    for report in before, after:
        if report["status"] != "passed":
            raise ValueError("incomplete integration")
    a, b = before["load"], after["load"]
    for key in ("workload", "poll_interval_ms", "percentile", "checks"):
        if a[key] != b[key]:
            raise ValueError("different protocols")
    lines = [
        "# Aegis 本机合成调度对照",
        "",
        "基线使用 46bd149 的 dispatch.py 与 aegis_sidecar.py，其他业务逻辑与优化版相同。"
        "优化版复用内部 HTTP 连接，执行回调完成时立即唤醒等待线程。"
        "一次测量同时包含两项改动，无法分别归因。",
        "",
        "单 API worker，Aegis 两个执行线程，回环 HTTP。"
        "每个客户端依次发起新会话，reference 调用一次 synthetic_echo，核对随机标记及工具次数。"
        "提交后立即读状态，未完成时等待 50 ms 再读。端到端包含轮询，吞吐为完成数除以耗时。"
        "分位数只统计正确完成的任务，采用最近秩法。",
        "",
        "各列按对照 → 优化排列。时延单位为毫秒，吞吐单位为任务/秒。",
        "",
        "|并发与窗口|完成/尝试|吞吐|吞吐变化|提交 P95|终态 P50|终态 P95|终态 P99|终态 P95 变化|",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def pair(x, y):
        return f"{x} → {y}"

    def change(x, y):
        return f"{(y / x - 1) * 100:+.1f}%"

    for i, (x, y) in enumerate(
        zip([*a["stages"], a["steady_60s"]], [*b["stages"], b["steady_60s"]], strict=True)
    ):
        fixed = i < len(a["stages"])
        if x["concurrency"] != y["concurrency"] or (fixed and x["attempted"] != y["attempted"]):
            raise ValueError("unmatched stages")
        if any(s["attempted"] != s["completed"] or s["failures"] for s in (x, y)):
            raise ValueError("inspect failures before comparison")
        rates = x["completed_per_second"], y["completed_per_second"]
        xt, yt = x["terminal_ms"], y["terminal_ms"]
        cells = [
            str(x["concurrency"]) + (" · 定量" if fixed else " · 60 秒"),
            pair(*(f"{s['completed']}/{s['attempted']}" for s in (x, y))),
            pair(*rates),
            change(*rates),
            pair(x["submit_ms"]["p95"], y["submit_ms"]["p95"]),
            *(pair(xt[k], yt[k]) for k in ("p50", "p95", "p99")),
            change(xt["p95"], yt["p95"]),
        ]
        lines.append("|" + "|".join(cells) + "|")
    lines += [
        "",
        "## 验证边界",
        "",
        "每版分别执行一次，先优化后对照。定量档 1、5、10 并发各 100 个任务。"
        "60 秒档为 5 并发，计入排空时间。两组均运行取消、重启不重放、SSE 重连等集成检查。"
        "10 个同键请求只产生一个运行，同租户他人与跨租户对完成任务各 30 个访问检查均返回 404。",
        "",
        "压测不包含付费模型推理、真实业务库或采购动作。不能推断生产 SLA、模型吞吐或长期稳定性。"
        "首次沙箱试跑在进程回收时超时，未纳入表格。",
        "",
        "[基线 JSON](aegis-load-control.json) · [优化 JSON](aegis-load.json)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    control, current = [
        json.loads((DOCS / name).read_text(encoding="utf8"))
        for name in ("aegis-load-control.json", "aegis-load.json")
    ]
    (DOCS / "aegis-load-comparison.md").write_text(compare(control, current), encoding="utf8")
