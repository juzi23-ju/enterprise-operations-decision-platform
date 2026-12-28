"""Additional keyword-confounder stress set; the first new cohort is not modified."""

import argparse
import json
from pathlib import Path

from scripts.eval_case_recall import run, spec


def stress_spec():
    cfg = spec()
    positives = [r for r in cfg["queries"] if r["category"] == "positive"][::3]
    confounders = [
        "库存系统数据库和服务器的历史成本如何对照？",
        "库存管理软件研发费用和项目成本比较，找历史案例。",
        "备货员工的工资成本与绩效考核，有历史案例吗？",
        "订货系统前端界面改版的成本要多少，和旧版比较。",
        "库存补货应用部署服务器的服务费用和吞吐率历史对照。",
        "我要库存数据表索引优化的历史案例，比较查询成本。",
        "库存游戏道具的购买成本与历史案例，不是门店补货。",
        "库存失窃法律赔偿的历史案例，计算诉讼成本。",
    ]
    queries = []
    for i, row in enumerate(positives):
        for j, text in enumerate(
            (confounders[i], f"查找 shop-999 sku-{900 + i} 的历史门店补货方案成本对照。")
        ):
            queries.append(
                {
                    "id": f"stress-{i}-{j}",
                    "query": text,
                    "scope": row["scope"],
                    "gold": None,
                    "category": "query_negative",
                }
            )
    return {**cfg, "schema": "case-recall-keyword-stress-v1", "queries": queries}


def guard_spec():
    cfg = spec()
    positives = [r for r in cfg["queries"] if r["category"] == "positive"][::3]
    off_domain = [
        "计算库存平台云主机和数据库的总费用，以历史案例对照。",
        "门店订货软件的API调用费用、连接池性能怎么样？",
        "关于游戏道具的库存补充，比较装备的成本。",
        "备货员的工资和劳动合同费用，对照历史方案。",
        "库存可视化界面前端代码改造的费用比较。",
        "求订货应用的服务器硬件预算及历史吞吐量。",
        "库存系统 SQL 索引优化案例和延迟成本。",
        "店内库存被盗产生的诉讼费用怎么计算？",
    ]
    queries = []
    for i, row in enumerate(positives):
        line = row["scope"]["lines"][0]
        entity = f"{line['store_id']} {line['product_id']}"
        texts = (
            (f"{entity} 这次备货想比一下历史候选与基线成本和服务率。", row["gold"], "positive"),
            (
                f"请核对 {line['store_id']} sku-{950 + i} 以前订货案例的配对成本。",
                None,
                "query_negative",
            ),
            (off_domain[i], None, "query_negative"),
        )
        for j, (text, gold, category) in enumerate(texts):
            queries.append(
                {
                    "id": f"guard-check-{i}-{j}",
                    "query": text,
                    "scope": row["scope"],
                    "gold": gold,
                    "category": category,
                }
            )
    return {**cfg, "schema": "case-query-guard-new-v1", "queries": queries}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", type=Path, required=True)
    p.add_argument("--freeze-only", action="store_true")
    p.add_argument("--guard-check", action="store_true")
    p.add_argument("--model-root", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    factory = guard_spec if a.guard_check else stress_spec
    if a.freeze_only:
        with a.freeze.open("x", encoding="utf8") as f:
            json.dump(factory(), f, ensure_ascii=False, indent=2)
            f.write("\n")
    else:
        cfg = json.loads(a.freeze.read_text(encoding="utf8"))
        if cfg != factory():
            raise RuntimeError("stress cohort changed")
        run(cfg, a.model_root, a.output)


if __name__ == "__main__":
    main()
