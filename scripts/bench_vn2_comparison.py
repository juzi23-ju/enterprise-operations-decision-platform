"""P15: bounded in-process, synthetic comparison API benchmark. No cloud or real data."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import platform
import statistics
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

from operations.main import create_app
from operations.security import issue_session
from operations.storage import Store
from operations.vn2_domain import Vn2Domain
from scripts.run_vn2_smoke import FixtureRepository

ROOT = Path(__file__).resolve().parents[1]
PATH = "/api/vn2/strategy-comparison"
PARAMS = {
    "baseline_id": "naive_ma8_cov3_sf0",
    "candidate_id": "ma13_cov3_sf0",
    "window_start": 62,
}
TABLES = ("vn2_proposals", "vn2_executions", "vn2_budget_ledger", "vn2_execution_effects")


def counts(store):
    with store.connect() as db:
        return {
            table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in TABLES
        }


def benchmark():
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=logs, ignore_cleanup_errors=True) as directory:
        store = Store(Path(directory) / "isolated.db")
        store.initialize()
        with store.connect(write=True) as db:
            db.executemany(
                "INSERT INTO users(id,tenant,role) VALUES(?,?,?)",
                (("buyer", "A", "buyer"), ("other", "B", "buyer")),
            )
        with TestClient(create_app(store=store, executor="local")) as client:
            client.app.state.tools._vn2 = Vn2Domain(FixtureRepository())
            auth = {"Authorization": f"Bearer {issue_session(store, 'buyer')}"}
            other = {"Authorization": f"Bearer {issue_session(store, 'other')}"}
            assert client.get(PATH, params=PARAMS, headers=other).status_code == 403
            assert (
                client.get(PATH, params={**PARAMS, "window_start": 134}, headers=auth).status_code
                == 403
            )
            result = client.get(PATH, params=PARAMS, headers=auth)
            assert result.status_code == 200
            expected = result.json()
            assert expected["source_data_origin"] == "synthetic:smoke_fixture"
            before = counts(store)

            def request(_):
                start = time.perf_counter()
                response = client.get(PATH, params=PARAMS, headers=auth)
                elapsed_ms = (time.perf_counter() - start) * 1000
                return elapsed_ms, response.status_code == 200 and response.json() == expected

            stages = []
            for workers in (1, 4, 8, 16):
                start = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    rows = list(pool.map(request, range(24)))
                elapsed = time.perf_counter() - start
                samples = sorted(value for value, _ in rows)
                matched = sum(ok for _, ok in rows)
                stages.append(
                    {
                        "workers": workers,
                        "requests": len(rows),
                        "exact_matches": matched,
                        "p50_ms": round(statistics.median(samples), 2),
                        "p95_ms": round(samples[math.ceil(0.95 * len(samples)) - 1], 2),
                        "requests_per_second": round(len(rows) / elapsed, 2),
                    }
                )
                assert matched == len(rows)
            after = counts(store)
            assert before == after == dict.fromkeys(TABLES, 0)

    return {
        "source": "synthetic:smoke_fixture",
        "transport": "ASGI TestClient in process; not production network or load capacity",
        "python": platform.python_version(),
        "platform": platform.system(),
        "params": PARAMS,
        "stages": stages,
        "business_table_rows_before": before,
        "business_table_rows_after": after,
        "cross_tenant_and_holdout_rejected": True,
        "baseline": {
            k: expected["baseline"][k]
            for k in ("total_cost", "fill_rate", "lost_units", "ending_units")
        },
        "candidate": {
            k: expected["candidate"][k]
            for k in ("total_cost", "fill_rate", "lost_units", "ending_units")
        },
        "delta": expected["delta"],
        "alerts": expected["alerts"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = benchmark()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
