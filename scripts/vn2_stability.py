"""Explore existing VN2 aggregate windows. No dataset, model or database access."""

import hashlib
import json
from decimal import Decimal as D
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DEV = (62, 70, 78, 86, 94, 102)
VAL = (110, 118, 126)
BASE = "naive_ma8_cov3_sf0"
CURRENT = "ma13_cov3_sf0"
SEASON = "official_seasonal_cov4_sf0"
FIXED = {"MA8": BASE, "MA13": CURRENT, "seasonal": SEASON}


def read():
    raw = (ROOT / "docs/vn2-baselines.json").read_bytes()
    report = json.loads(raw, parse_float=D)
    configs = {}
    for key in ("split", "candidates"):
        content = (ROOT / f"evaluation/vn2-{key}.json").read_bytes()
        if hashlib.sha256(content).hexdigest() != report["inputs"][key + "_sha256"]:
            raise ValueError("protocol digest mismatch")
        configs[key] = json.loads(content, parse_float=D)
    grid = configs["candidates"]["candidates"]
    ids = {c["candidate_id"] for c in grid}
    if (
        len(ids) != 60
        or report["selection"]["frozen_candidate_id"] != CURRENT
        or report["status"] != "completed"
        or report["selection"]["holdout_used"] is not False
    ):
        raise ValueError("unexpected report")
    return validate(report["candidates"], ids), hashlib.sha256(raw).hexdigest()


def validate(candidates, ids):
    data = {}
    for c in candidates:
        name = c["candidate_id"]
        if name in data or name not in ids or c["scenario"] != "base":
            raise ValueError("invalid candidate")
        windows = data[name] = {}
        for w in c["windows"]:
            t = w["start_week"]
            if (
                t not in DEV + VAL
                or t in windows
                or w["split"] != ("development" if t in DEV else "validation")
            ):
                raise ValueError("unexpected window")
            if w["currency"] != "EUR" or w["scored_weeks"] != [3, 4, 5, 6, 7, 8]:
                raise ValueError("incompatible scoring")
            for k in ("total_cost", "holding_cost", "lost_cost", "fill_rate", "lost_units"):
                if type(w[k]) not in (int, D) or not D(w[k]).is_finite() or w[k] < 0:
                    raise ValueError("invalid or missing metric")
            if (
                w["total_cost"] <= 0
                or w["total_cost"] != w["holding_cost"] + w["lost_cost"]
                or w["fill_rate"] > 1
                or type(w["lost_units"]) is not int
            ):
                raise ValueError("invalid metric")
            windows[t] = w
        if set(windows) != set(DEV + VAL):
            raise ValueError("missing window")
    if set(data) != ids:
        raise ValueError("missing candidates")
    return data


def choose(history, robust):
    def avg(name, key):
        return mean(D(w[key]) for w in history[name])

    floor = avg(BASE, "fill_rate")

    def objective(name):
        cost = avg(name, "total_cost")
        worst = max(
            D(w["total_cost"]) / b["total_cost"] - 1
            for w, b in zip(history[name], history[BASE], strict=True)
        )
        return (worst if robust else cost, cost, name)

    return min((n for n in history if avg(n, "fill_rate") >= floor), key=objective)


def schedule(data, weeks, method):
    if method in FIXED:
        return [FIXED[method]] * len(weeks)

    def fit(before):
        history = {n: [ws[t] for t in DEV if t < before] for n, ws in data.items()}
        return choose(history, method == "minimax")

    if weeks == VAL:
        return [fit(VAL[0])] * len(VAL)
    return [fit(t) for t in weeks]


def summary(data, weeks, names):
    rows = [data[n][t] for n, t in zip(names, weeks, strict=True)]
    base = [data[BASE][t] for t in weeks]
    costs = [D(w["total_cost"]) for w in rows]
    ref = [D(w["total_cost"]) for w in base]
    diff = [a - b for a, b in zip(costs, ref, strict=True)]
    loo = [(sum(diff) - v) / (len(diff) - 1) for v in diff]
    fill = [D(w["fill_rate"]) for w in rows]
    change = mean(fill) - mean(D(w["fill_rate"]) for w in base)

    def money(x):
        return format(x, ".2f")

    def pct(x):
        return format(x * 100, ".3f")

    return dict(
        mean_eur=money(mean(costs)),
        holding_eur=money(mean(D(w["holding_cost"]) for w in rows)),
        lost_eur=money(mean(D(w["lost_cost"]) for w in rows)),
        mean_fill_pct=pct(mean(fill)),
        min_fill_pct=pct(min(fill)),
        fill_delta_pp=pct(change),
        lost_units=sum(w["lost_units"] for w in rows),
        mean_delta_eur=money(mean(diff)),
        cost_change_pct=pct(sum(diff) / sum(ref)),
        worst_change_pct=pct(max(a / b for a, b in zip(diff, ref, strict=True))),
        wins=sum(v < 0 for v in diff),
        ties=diff.count(0),
        losses=sum(v > 0 for v in diff),
        leave_one_out_eur=[money(min(loo)), money(max(loo))],
        flags=[
            label
            for label, flag in (
                ("no_mean_gain", sum(diff) >= 0),
                ("lower_fill", change < 0),
                ("sign_flip", min(loo) < 0 < max(loo)),
            )
            if flag
        ],
        windows=[
            dict(
                week=t,
                candidate=n,
                total_eur=money(costs[i]),
                delta_eur=money(diff[i]),
                fill_pct=pct(fill[i]),
                lost_units=rows[i]["lost_units"],
            )
            for i, (t, n) in enumerate(zip(weeks, names, strict=True))
        ],
    )


def evaluate(data):
    return {
        label: {
            method: summary(data, weeks, schedule(data, weeks, method))
            for method in [*FIXED, "mean", "minimax"]
        }
        for label, weeks in (("rolling", DEV[2:]), ("validation", VAL))
    }


if __name__ == "__main__":
    data, sha = read()
    report = dict(
        source_sha256=sha,
        scope="exposed_observed_sales_proxy",
        currency="EUR",
        candidate_count=len(data),
        **evaluate(data),
    )
    (ROOT / "docs/vn2-stability.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    for split in ("rolling", "validation"):
        for name, r in report[split].items():
            print(
                split,
                name,
                r["cost_change_pct"],
                r["fill_delta_pp"],
                r["worst_change_pct"],
                r["leave_one_out_eur"],
                [w["candidate"] for w in r["windows"]],
            )
