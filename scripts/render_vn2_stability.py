"""Render the exposure-labelled aggregate report as standalone offline HTML."""

import json
from html import escape
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
LABELS = {
    "MA8": "MA8 基线",
    "MA13": "MA13 当前策略",
    "seasonal": "季节近似",
    "mean": "均值成本优先",
    "minimax": "最坏变化优先",
}

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f4f5ef;color:#183431;
font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1140px;margin:auto;padding:36px 4vw}
header{padding:30px;background:#103c36;color:white;border-radius:15px}
small{letter-spacing:.12em;color:#a6e3c9}h1{font-size:clamp(23px,4vw,38px);margin:.35em 0}
h2{margin:32px 0 4px}p{margin:8px 0 16px}
.wrap,details{background:white;border:1px solid #dbe4dc;border-radius:10px;margin:10px 0}
.wrap{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;
font-variant-numeric:tabular-nums;font-size:14px}
th,td{text-align:right;padding:11px 13px;border-bottom:1px solid #e8eee9}
th{color:#526964;background:#eef3ed;font-weight:500}
td:first-child,th:first-child{text-align:left}
tr:hover td{background:#f0f9f5}summary{cursor:pointer;padding:14px;font-weight:650}
section{padding:0 14px 10px}.up{color:#a3451f}.down{color:#087056}
b{font-variant-numeric:tabular-nums}footer{color:#516460;overflow-wrap:anywhere}
.bar{display:inline-block;width:100px;background:#e9eeec;height:8px;margin-left:10px}
i{display:block;height:100%;background:#358472}
"""


def table(head, rows):
    return (
        '<div class="wrap"><table><thead><tr>'
        + "".join(f"<th>{h}</th>" for h in head.split())
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def delta(v):
    color = "down" if v.startswith("-") else "up" if float(v) > 0 else ""
    return f'<b class="{color}">{v}</b>'


def panel(title, group, selected):
    overview = []
    details = []
    peak = max(float(r["mean_eur"]) for r in group.values())
    for key, name in LABELS.items():
        r = group[key]
        bar = 100 * float(r["mean_eur"]) / peak
        overview.append(
            [
                name,
                r["mean_eur"] + f'<span class="bar"><i style="width:{bar}%"></i></span>',
                delta(r["cost_change_pct"]),
                r["mean_fill_pct"],
                r["fill_delta_pp"],
                r["min_fill_pct"],
                f"{r['wins']}/{r['ties']}/{r['losses']}",
            ]
        )
        windows = [
            [
                w["week"],
                escape(w["candidate"]),
                w["total_eur"],
                delta(w["delta_eur"]),
                w["fill_pct"],
                w["lost_units"],
            ]
            for w in r["windows"]
        ]
        a, b = r["leave_one_out_eur"]
        warning = "。去掉一个窗口可能改变成本差的正负方向" if "sign_flip" in r["flags"] else ""
        opened = " open" if key == selected else ""
        details.append(
            f"<details{opened}><summary>{name} · 逐窗明细</summary><section>"
            f"平均持有成本 €{r['holding_eur']}　平均缺货损失 €{r['lost_eur']}　"
            f"最差单窗成本变化 {r['worst_change_pct']}%"
            + table("起始周 实际策略 总成本€ 成本差€ 满足率% 缺货件数", windows)
            + f"删去任一窗后，平均成本差范围为 €{a} 至 €{b}{warning}。</section></details>"
        )
    return (
        f"<h2>{title}</h2>"
        + table("方案 窗均成本€ 成本变化% 满足率% 变化百分点 最低满足率% 胜/平/负", overview)
        + "".join(details)
    )


def render(report):
    dev = report["rolling"]["minimax"]
    val = report["validation"]["minimax"]
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VN2 补货策略稳定性</title><style>{STYLE}</style><main>
<header><small>VN2　 /　 60 个候选　 /　 已曝光历史窗口</small>
<h1>补货策略的成本与服务水平</h1>
最坏变化优先规则在开发期的成本变化为 {dev["cost_change_pct"]}%，
满足率变化为 {dev["fill_delta_pp"]} 个百分点。
用六个开发窗选出的策略为 {escape(val["windows"][0]["candidate"])}，
验证期成本变化为 {val["cost_change_pct"]}%。</header>
<p>变化均相对 MA8。绿色为成本下降，棕色为成本上升。胜负按单窗成本判定。
服务水平按窗口等权平均。点击策略名称所在的折叠栏查看明细。</p>
{panel("选型验证　·　固定策略，3 窗", report["validation"], "MA13")}
{panel("滚动开发　·　2 窗热身，4 窗比较", report["rolling"], "minimax")}
<footer>每窗独立初始化。模拟成本由持有成本和缺货损失构成，单位 EUR。
两个新规则仅在先前开发窗平均满足率达到 MA8 的候选中选择，不能保证未来满足率。
原 MA13 已用验证窗选型。季节策略为项目近似实现。
已曝光数据只支持探索性比较，不代表独立验收或企业实际节省。
<p>输入报告 SHA-256　{escape(report["source_sha256"])}</p></footer></main></html>"""


if __name__ == "__main__":
    report = json.loads((DOCS / "vn2-stability.json").read_text(encoding="utf8"))
    (DOCS / "vn2-stability.html").write_text(render(report), encoding="utf8")
