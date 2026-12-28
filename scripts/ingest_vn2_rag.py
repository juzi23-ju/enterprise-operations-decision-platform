"""Build and ingest the VN2 RAG corpus into a specified platform Store.

Corpus classes (all access is read-only; sealed paths are never opened):
- Rules (36): ``02-rag-corpus/rules/RULE-*.md`` -> origin ``internal``.
- Entity cards: aggregated from ``fact_weekly_sales.csv`` with week <= as_of_week
  (never the prebuilt full-history ``entity_cards.jsonl``, whose stats cover all
  157 weeks including holdout 134-157) -> origin ``derived:vn2``.
- Anomaly events: filtered by week_date (week 1 = 2021-04-12, Monday) <= as_of ->
  origin ``derived:vn2``.
- Historical cases: generated from repo ``docs/vn2-baselines.json``; explicitly
  marked as historical proxy simulations, not real costs -> ``derived:vn2``.

No raw VN2 sales detail rows enter any document body. Re-running upserts by id
(version increments are accepted and noted in the summary); the corpus content
digest is stable for identical input.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from pydantic import ValidationError

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from operations.knowledge import Knowledge  # noqa: E402
from operations.schemas import VN2_MAX_AS_OF_WEEK, Document  # noqa: E402
from operations.security import Actor, Problem  # noqa: E402
from operations.storage import Store, digest  # noqa: E402

ALL_ROLES = ["buyer", "approver", "admin"]
WEEK1_DATE = date(2021, 4, 12)  # Monday; week_idx = floor((date - week1) / 7) + 1
ENTITY_CARD_CAP = 599
FORBIDDEN_PATH_FRAGMENTS = ("sealed", "eval_demand", "official_replay")
DEFAULT_BASELINES = _REPO_ROOT + "/docs/vn2-baselines.json"


def _check_parts(parts):
    for part in parts:
        lowered = str(part).lower()
        if any(fragment in lowered for fragment in FORBIDDEN_PATH_FRAGMENTS):
            raise ValueError("sealed_or_forbidden_path")


def _dataset_dir(dataset, parts):
    _check_parts(parts)
    root = Path(dataset).resolve()
    target = root.joinpath(*parts).resolve()
    if not target.is_relative_to(root) or not target.is_dir():
        raise FileNotFoundError(str(Path(*parts)))
    return target


def _dataset_file(dataset, parts):
    _check_parts(parts)
    root = Path(dataset).resolve()
    target = root.joinpath(*parts).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise FileNotFoundError(str(Path(*parts)))
    return target


def _clip(value, limit):
    text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _make_id(prefix, raw, used):
    clean = re.sub(r"[^A-Za-z0-9_-]+", "-", str(raw)).strip("-") or "X"
    candidate = f"{prefix}-{clean}"
    if len(candidate) > 64:
        suffix = hashlib.sha1(str(raw).encode("utf-8")).hexdigest()[:8]
        candidate = f"{prefix}-{clean[: 64 - len(prefix) - 1 - len(suffix) - 1]}-{suffix}"
    if candidate in used:
        suffix = hashlib.sha1(f"{raw}:{len(used)}".encode()).hexdigest()[:8]
        candidate = f"{candidate[: 64 - 9]}-{suffix}"
    used.add(candidate)
    return candidate


def _week_from_date(value):
    text = str(value).strip()[:10]
    day = date.fromisoformat(text)
    delta = (day - WEEK1_DATE).days
    if delta < 0:
        return None
    return delta // 7 + 1


def _parse_rule_frontmatter(text):
    lines = text.splitlines()
    meta = {}
    body = text.strip()
    if lines and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            if lines[index].strip() in ("---", "..."):
                for line in lines[1:index]:
                    if ":" in line and not line[:1].isspace():
                        key, value = line.split(":", 1)
                        value = value.strip()
                        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                            value = value[1:-1]
                        meta[key.strip()] = value
                body = "\n".join(lines[index + 1 :]).strip()
                break
    return meta, body


def _record_lookup(record):
    lookup = {}
    for key, value in record.items():
        normalized = str(key).strip().lower().replace(" ", "_").replace("-", "_")
        lookup[normalized] = value
    return lookup


def _pick(lookup, *aliases):
    for alias in aliases:
        value = lookup.get(alias)
        if value is not None and value != "":
            return value
    return None


def _build_rules(dataset, categories, rejected):
    rules_dir = _dataset_dir(dataset, ("02-rag-corpus", "rules"))
    files = sorted(
        path
        for path in rules_dir.iterdir()
        if path.is_file() and re.fullmatch(r"RULE-\d+\.md", path.name, re.I)
    )
    for path in files:
        try:
            text = path.read_text(encoding="utf-8-sig")
        except OSError:
            rejected["rules:unreadable"] += 1
            continue
        meta, body = _parse_rule_frontmatter(text)
        identifier = str(meta.get("doc_id") or meta.get("id") or path.stem).strip().upper()
        if not re.fullmatch(r"RULE-\d+", identifier):
            rejected["rules:invalid_id"] += 1
            continue
        title = re.sub(r"^#+\s*", "", str(meta.get("title") or identifier).strip())
        title = title.replace("\r", " ").replace("\n", " ").strip() or identifier
        title = _clip(title, 150)
        try:
            document = Document(
                id=identifier,
                title=title,
                body=body,
                origin="internal",
                roles=list(ALL_ROLES),
            )
        except ValidationError:
            rejected["rules:validation_error"] += 1
            continue
        categories["rules"].append(document)


def _parse_int(value):
    text = str(value).strip()
    if not text:
        raise ValueError("empty")
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    number = float(text)
    if not number.is_integer():
        raise ValueError("non_integer")
    return int(number)


def _parse_stock(value):
    lowered = str(value).strip().lower()
    if lowered in ("true", "1"):
        return True
    if lowered in ("false", "0"):
        return False
    raise ValueError("invalid_in_stock")


def _build_entity_cards(dataset, as_of_week, categories, rejected, skipped):
    path = _dataset_file(dataset, ("01-vn2-derived", "fact_weekly_sales.csv"))
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if not header:
            raise ValueError("fact_weekly_sales_empty_header")
        lowered = {name.strip().lower(): pos for pos, name in enumerate(header)}

        def col(choices):
            for choice in choices:
                if choice in lowered:
                    return lowered[choice]
            return None

        store_col = col(("store_id",))
        product_col = col(("product_id",))
        sales_col = col(("sales_qty", "sales", "units_sold"))
        stock_col = col(("in_stock",))
        week_col = col(("week_idx", "week_index", "week", "week_no"))
        date_col = col(("week_date",))
        if None in (store_col, product_col, sales_col, stock_col):
            raise ValueError("fact_weekly_sales_missing_columns")
        if week_col is None and date_col is None:
            raise ValueError("fact_weekly_sales_missing_week")
        for row in reader:
            try:
                if len(row) != len(header):
                    raise ValueError("malformed_row")
                if week_col is not None:
                    week_idx = _parse_int(row[week_col])
                else:
                    week_idx = _week_from_date(row[date_col])
                    if week_idx is None:
                        continue
                if not 1 <= week_idx <= as_of_week:
                    continue
                store_id = row[store_col].strip()
                product_id = row[product_col].strip()
                sales_qty = _parse_int(row[sales_col])
                in_stock = _parse_stock(row[stock_col])
                if not store_id or not product_id or sales_qty < 0:
                    raise ValueError("invalid_row")
            except (ValueError, IndexError):
                rejected["entity_cards:fact_row_invalid"] += 1
                continue
            rows.append((store_id, product_id, week_idx, sales_qty, in_stock))
    stats = {}
    for store_id, product_id, _week_idx, sales_qty, in_stock in rows:
        entry = stats.setdefault(
            (store_id, product_id),
            {"n": 0, "total": 0, "total_sq": 0, "zero": 0, "oos": 0},
        )
        entry["n"] += 1
        entry["total"] += sales_qty
        entry["total_sq"] += sales_qty * sales_qty
        entry["zero"] += 1 if sales_qty == 0 else 0
        entry["oos"] += 0 if in_stock else 1
    combos = sorted(stats)
    if len(combos) > ENTITY_CARD_CAP:
        skipped["entity_cards_over_599_cap"] += len(combos) - ENTITY_CARD_CAP
        combos = combos[:ENTITY_CARD_CAP]
    used_ids = set()
    for store_id, product_id in combos:
        entry = stats[(store_id, product_id)]
        n = entry["n"]
        mean = entry["total"] / n if n else 0.0
        variance = max(entry["total_sq"] / n - mean * mean, 0.0) if n else 0.0
        std = math.sqrt(variance)
        cv = (std / mean) if mean > 0 else 0.0
        zero_ratio = entry["zero"] / n if n else 0.0
        oos_ratio = entry["oos"] / n if n else 0.0
        identifier = _make_id("CARD", f"{store_id}-{product_id}", used_ids)
        title = _clip(f"VN2 店品档案 {store_id}/{product_id}（截至第{as_of_week}周）", 150)
        body = (
            f"VN2 店品历史档案（derived:vn2，仅聚合派生）。门店 {store_id}，产品 {product_id}。"
            f"统计口径：第 1 周至第 {as_of_week} 周（含）历史销量观测，共 {n} 个店品周；"
            f"周均销量 {mean:.4f} 件；销量变异系数 CV {cv:.4f}（总体标准差/均值）；"
            f"零销量周占比 {zero_ratio * 100:.2f}%；缺货周（in_stock=false）占比 "
            f"{oos_ratio * 100:.2f}%。数据来源：fact_weekly_sales.csv 按 as_of 周聚合，"
            f"非真实成本；不包含第 {as_of_week + 1} 周及以后的数据。"
        )
        try:
            document = Document(
                id=identifier,
                title=title,
                body=body,
                origin="derived:vn2",
                roles=list(ALL_ROLES),
            )
        except ValidationError:
            rejected["entity_cards:validation_error"] += 1
            continue
        categories["entity_cards"].append(document)


def _build_anomaly_events(dataset, as_of_week, categories, rejected, skipped):
    path = _dataset_file(dataset, ("01-vn2-derived", "anomaly_events.jsonl"))
    used_ids = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            rejected["anomaly_events:invalid_json"] += 1
            continue
        if not isinstance(record, dict):
            rejected["anomaly_events:invalid_record"] += 1
            continue
        lookup = _record_lookup(record)
        raw_id = _pick(lookup, "event_id", "id", "anomaly_id", "case_id")
        week_date = _pick(lookup, "week_date", "date", "week_start")
        week_value = _pick(lookup, "week_idx", "week_index", "week")
        week_idx = None
        if week_date is not None:
            try:
                week_idx = _week_from_date(week_date)
            except ValueError:
                rejected["anomaly_events:invalid_week_date"] += 1
                continue
        elif week_value is not None:
            try:
                if isinstance(week_value, str) and re.match(
                    r"^\d{4}-\d{2}-\d{2}", week_value.strip()
                ):
                    week_idx = _week_from_date(week_value)
                else:
                    week_idx = _parse_int(week_value)
            except ValueError:
                rejected["anomaly_events:invalid_week"] += 1
                continue
        else:
            rejected["anomaly_events:missing_week"] += 1
            continue
        if week_idx is None:
            skipped["anomaly_events_before_week1"] += 1
            continue
        if week_idx > as_of_week:
            skipped["anomaly_events_after_as_of"] += 1
            continue
        event_type = _pick(lookup, "event_type", "type", "anomaly_type", "kind", "category")
        event_type = str(event_type or "unknown_event")
        store_id = str(_pick(lookup, "store_id", "store") or "unknown_store")
        product_id = str(_pick(lookup, "product_id", "product") or "unknown_product")
        rule_name = _pick(lookup, "rule_name", "rule", "rule_id", "rule_title", "trigger_rule")
        rule_text = str(rule_name) if rule_name is not None else "未提供"
        units = _pick(lookup, "units_sold", "sales_qty", "sales", "qty", "units")
        units_text = str(units) if units is not None else "未提供"
        event_key = str(raw_id) if raw_id is not None else f"line-{line_number}"
        identifier = _make_id("ANOM", event_key, used_ids)
        date_text = str(week_date) if week_date is not None else "未提供"
        title = _clip(f"VN2 异常事件 {event_key}：{event_type}（{store_id}/{product_id}）", 150)
        body = (
            f"VN2 异常事件记录（derived:vn2）。事件类型：{event_type}；门店：{store_id}；"
            f"产品：{product_id}；周次：第 {week_idx} 周（week_date={date_text}）；"
            f"规则名：{rule_text}；units_sold={units_text}（单值聚合，派生字段）。"
            f"数据来源：anomaly_events.jsonl，按 week1=2021-04-12（周一）换算周次并过滤至"
            f"第 {as_of_week} 周（含）；不包含原始销量明细行。"
        )
        try:
            document = Document(
                id=identifier,
                title=title,
                body=body,
                origin="derived:vn2",
                roles=list(ALL_ROLES),
            )
        except ValidationError:
            rejected["anomaly_events:validation_error"] += 1
            continue
        categories["anomaly_events"].append(document)


def _candidate_summary(candidate, split):
    summary = (candidate or {}).get("summary") or {}
    return summary.get(split) or {}


def _fmt_metric(summary, key, digits=2):
    value = summary.get(key)
    if value is None:
        return "N/A"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _build_cases(categories, rejected, skipped, baselines_path=None):
    path = Path(baselines_path) if baselines_path else Path(DEFAULT_BASELINES)
    if not path.is_file():
        skipped["cases:baselines_missing"] += 1
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        rejected["cases:baselines_unreadable"] += 1
        return
    if payload.get("status") != "completed":
        skipped["cases:baselines_not_completed"] += 1
        return
    candidates = {
        item.get("candidate_id"): item
        for item in payload.get("candidates", [])
        if isinstance(item, dict) and item.get("candidate_id")
    }
    selection = payload.get("selection") or {}
    protocol_selection = (payload.get("protocol") or {}).get("selection") or {}
    inputs = payload.get("inputs") or {}
    rule = selection.get("rule") or protocol_selection.get("rule") or "N/A"
    frozen_id = selection.get("frozen_candidate_id") or (
        (selection.get("frozen_candidate") or {}).get("candidate_id")
    )
    official_id = selection.get("official_baseline_id") or protocol_selection.get(
        "official_baseline_id"
    )
    if not official_id:
        official_id = inputs.get("official_baseline_id")
    naive_id = "naive_ma8_cov3_sf0"
    if naive_id not in candidates:
        naive_id = next(
            (
                cid
                for cid, item in candidates.items()
                if str(item.get("method", "")).startswith("naive")
            ),
            None,
        )
    official = candidates.get(official_id)
    frozen = candidates.get(frozen_id)
    naive = candidates.get(naive_id)

    caveat = (
        "口径：成本为历史销量代理 base 场景滚动回放结果（derived），非真实企业成本，"
        "亦非官方隔离回放成绩；持出周 134-157 未使用；官方公开竞赛数字不作为本项目成绩。"
    )

    def add(identifier, title, body):
        try:
            document = Document(
                id=identifier,
                title=_clip(title, 150),
                body=body,
                origin="derived:vn2",
                roles=list(ALL_ROLES),
            )
        except ValidationError:
            rejected["cases:validation_error"] += 1
            return
        categories["cases"].append(document)

    if frozen:
        val = _candidate_summary(frozen, "validation")
        dev = _candidate_summary(frozen, "development")
        official_val = _candidate_summary(official, "validation")
        body = (
            f"VN2 历史决策案例（derived:vn2；历史代理模拟，非真实成本）。"
            f"验证区选定候选：{frozen.get('candidate_id')}（method={frozen.get('method')}，"
            f"coverage_weeks={frozen.get('coverage_weeks')}，"
            f"safety_factor={frozen.get('safety_factor')}）。"
            f"验证区平均总成本 {_fmt_metric(val, 'mean_total_cost')} EUR/窗"
            f"（验证窗数 {_fmt_metric(val, 'window_count', 0)}），"
            f"验证区平均 fill_rate {_fmt_metric(val, 'mean_fill_rate', 4)}；"
            f"开发区平均总成本 {_fmt_metric(dev, 'mean_total_cost')} EUR/窗。"
            f"官方基准候选 {official_id or 'N/A'} 验证区平均总成本 "
            f"{_fmt_metric(official_val, 'mean_total_cost')} EUR/窗，平均 fill_rate "
            f"{_fmt_metric(official_val, 'mean_fill_rate', 4)}。选型规则：{rule}。{caveat}"
        )
        add(
            "CASE-VN2-SELECTED",
            f"VN2 历史决策案例：验证区选定候选 {frozen.get('candidate_id')}（derived）",
            body,
        )
    else:
        skipped["cases:frozen_missing"] += 1

    if official:
        val = _candidate_summary(official, "validation")
        dev = _candidate_summary(official, "development")
        all_summary = _candidate_summary(official, "all")
        body = (
            f"VN2 历史决策案例（derived:vn2；历史代理模拟，非真实成本）。"
            f"官方季节性基准候选：{official.get('candidate_id')}"
            f"（method={official.get('method')}，coverage_weeks={official.get('coverage_weeks')}，"
            f"safety_factor={official.get('safety_factor')}）。"
            f"验证区平均总成本 {_fmt_metric(val, 'mean_total_cost')} EUR/窗，"
            f"平均 fill_rate {_fmt_metric(val, 'mean_fill_rate', 4)}；"
            f"开发区平均总成本 {_fmt_metric(dev, 'mean_total_cost')} EUR/窗，"
            f"平均 fill_rate {_fmt_metric(dev, 'mean_fill_rate', 4)}；"
            f"开发+验证平均总成本 {_fmt_metric(all_summary, 'mean_total_cost')} EUR/窗。"
            f"选型规则：{rule}。{caveat}"
        )
        add(
            "CASE-VN2-OFFICIAL",
            f"VN2 历史决策案例：官方季节性基准 {official.get('candidate_id')}（derived）",
            body,
        )
    else:
        skipped["cases:official_missing"] += 1

    if naive:
        val = _candidate_summary(naive, "validation")
        dev = _candidate_summary(naive, "development")
        body = (
            f"VN2 历史决策案例（derived:vn2；历史代理模拟，非真实成本）。"
            f"naive 基线候选：{naive.get('candidate_id')}（method={naive.get('method')}，"
            f"coverage_weeks={naive.get('coverage_weeks')}，"
            f"safety_factor={naive.get('safety_factor')}）。"
            f"验证区平均总成本 {_fmt_metric(val, 'mean_total_cost')} EUR/窗，"
            f"平均 fill_rate {_fmt_metric(val, 'mean_fill_rate', 4)}；"
            f"开发区平均总成本 {_fmt_metric(dev, 'mean_total_cost')} EUR/窗，"
            f"平均 fill_rate {_fmt_metric(dev, 'mean_fill_rate', 4)}。"
            f"选型规则：{rule}。{caveat}"
        )
        add(
            "CASE-VN2-NAIVE",
            f"VN2 历史决策案例：naive 基线 {naive.get('candidate_id')}（derived）",
            body,
        )
    else:
        skipped["cases:naive_missing"] += 1


def build_corpus(dataset, as_of_week=109, rules_only=False, baselines_path=None):
    """Build all corpus documents without touching a Store or evaluation files."""
    if isinstance(as_of_week, bool) or not isinstance(as_of_week, int):
        raise ValueError("invalid_as_of_week")
    if not 1 <= as_of_week <= VN2_MAX_AS_OF_WEEK:
        raise ValueError("as_of_week_out_of_range")
    categories = {
        "rules": [],
        "entity_cards": [],
        "anomaly_events": [],
        "cases": [],
    }
    rejected: Counter = Counter()
    skipped: Counter = Counter()
    _build_rules(dataset, categories, rejected)
    if not rules_only:
        _build_entity_cards(dataset, as_of_week, categories, rejected, skipped)
        _build_anomaly_events(dataset, as_of_week, categories, rejected, skipped)
        _build_cases(categories, rejected, skipped, baselines_path=baselines_path)
    return {"categories": categories, "rejected": rejected, "skipped": skipped}


def ingest_dataset(
    dataset,
    store,
    tenant="A",
    as_of_week=109,
    rules_only=False,
    baselines_path=None,
):
    """Build and upsert the corpus into ``store``; returns a JSON-ready summary."""
    tenant = str(tenant).strip()
    if not tenant:
        raise ValueError("tenant_required")
    built = build_corpus(
        dataset, as_of_week=as_of_week, rules_only=rules_only, baselines_path=baselines_path
    )
    actor = Actor(id="vn2-rag-ingest", tenant=tenant, role="admin", session="ingest")
    kb = Knowledge(store)
    written_counts = Counter()
    written_docs = {}
    rejected = Counter()
    for key, value in built["rejected"].items():
        rejected[key] += value
    for category, documents in built["categories"].items():
        for document in documents:
            try:
                kb.put(actor, document)
            except Problem as exc:
                rejected[f"{category}:{exc.code}"] += 1
                continue
            written_counts[category] += 1
            written_docs[document.id] = document
    canonical = sorted(
        (
            {
                "id": doc.id,
                "title": doc.title,
                "body": doc.body,
                "origin": doc.origin,
                "roles": sorted(doc.roles),
            }
            for doc in written_docs.values()
        ),
        key=lambda row: row["id"],
    )
    categories_summary = {
        name: written_counts.get(name, 0)
        for name in ("rules", "entity_cards", "anomaly_events", "cases")
    }
    return {
        "tenant": tenant,
        "as_of_week": as_of_week,
        "rules_only": bool(rules_only),
        "as_of_basis": (
            "week 1 = 2021-04-12 (Monday); only historical weeks <= as_of_week are used; "
            "holdout weeks 134-157 are never included"
        ),
        "counts": {**categories_summary, "total": sum(categories_summary.values())},
        "rejected": {"total": sum(rejected.values()), "by_reason": dict(sorted(rejected.items()))},
        "skipped": dict(sorted(built["skipped"].items())),
        "corpus_digest": digest(canonical),
        "idempotency": {
            "mode": "upsert_by_id",
            "same_id": (
                "existing id is overwritten and its version increments on each run "
                "(accepted); corpus_digest is unchanged for identical input"
            ),
        },
        "raw_detail_rows_in_corpus": 0,
        "note": (
            "rules origin=internal; entity cards, anomaly events and historical cases "
            "origin=derived:vn2; no sealed path was read"
        ),
    }


def build_parser():
    parser = argparse.ArgumentParser(
        description="Ingest the VN2 RAG corpus (rules, derived cards/events/cases) into a Store."
    )
    parser.add_argument("--dataset", required=True, type=Path, help="dataset package directory")
    parser.add_argument("--db", required=True, type=Path, help="target platform Store SQLite path")
    parser.add_argument("--tenant", default="A", help="tenant owning the ingested documents")
    parser.add_argument("--as-of-week", type=int, default=109, help="as-of week (default 109)")
    parser.add_argument(
        "--rules-only", action="store_true", help="ingest only the 36 RULE-*.md documents"
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        store = Store(args.db)
        store.initialize()
        summary = ingest_dataset(
            args.dataset,
            store,
            tenant=args.tenant,
            as_of_week=args.as_of_week,
            rules_only=args.rules_only,
        )
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "FAILED",
                    "code": "ingest_failed",
                    "detail": f"{type(exc).__name__}: {exc}",
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 1
    print(json.dumps({"status": "OK", **summary}, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
