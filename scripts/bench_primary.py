"""Closed-loop synthetic tasks over the isolated Aegis integration stack."""

import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import httpx

PATH = "/api/runs"


def distribution(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        f"p{q}": round(ordered[math.ceil(q * len(ordered) / 100) - 1] * 1000, 2)
        for q in (50, 95, 99)
    }


def measure(client):
    key = uuid4().hex
    payload = {"message": "echo " + key, "backend": "reference", "idempotency_key": key}
    start = time.perf_counter()
    try:
        response = client.post(PATH, json=payload)
        submitted = time.perf_counter()
        if response.status_code != 202:
            return f"submit_{response.status_code}", None, None
        path = PATH + "/" + response.json()["id"]
        while time.perf_counter() - start < 20:
            response = client.get(path)
            if response.status_code != 200:
                return f"read_{response.status_code}", None, None
            row = response.json()
            if row["status"] == "completed":
                if (
                    row["execution_engine"] != "aegis"
                    or key not in row["result"]["answer"]
                    or row["usage"]["tool_calls"] != 1
                ):
                    return "incorrect_result", None, None
                return "ok", submitted - start, time.perf_counter() - start
            if row["status"] not in ("queued", "running"):
                return row["status"], None, None
            time.sleep(0.05)
        return "deadline", None, None
    except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
        return type(exc).__name__, None, None


def summarize(samples, seconds):
    good = [s for s in samples if s[0] == "ok"]
    return dict(
        attempted=len(samples),
        completed=len(good),
        failures=dict(Counter(s[0] for s in samples if s[0] != "ok")),
        elapsed_seconds=round(seconds, 3),
        completed_per_second=round(len(good) / seconds, 3),
        submit_ms=distribution([s[1] for s in good]),
        terminal_ms=distribution([s[2] for s in good]),
    )


def stage(clients, concurrency, count=100, duration=0):
    start = []
    gate = Barrier(concurrency, action=lambda: start.append(time.perf_counter()))

    def worker(index):
        gate.wait(timeout=10)
        result = []
        client = clients[index % len(clients)]
        while (
            time.perf_counter() - start[0] < duration
            if duration
            else len(result) * concurrency + index < count
        ):
            result.append(measure(client))
        return result

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        groups = list(pool.map(worker, range(concurrency)))
    result = summarize([s for group in groups for s in group], time.perf_counter() - start[0])
    result["concurrency"] = concurrency
    print("Stage", concurrency, result, flush=True)
    return result


def probe(buyer, approver, other, terminal):
    key = uuid4().hex
    request = {"message": "echo " + key, "idempotency_key": key, "backend": "reference"}
    barrier = Barrier(10)

    def submit(_):
        barrier.wait(timeout=10)
        response = buyer.post(PATH, json=request)
        response.raise_for_status()
        return response.json()["id"]

    with ThreadPoolExecutor(max_workers=10) as pool:
        ids = set(pool.map(submit, range(10)))
        if len(ids) != 1:
            raise RuntimeError("duplicate platform run")
        run = ids.pop()
        row = terminal(buyer, run)
        if row["status"] != "completed" or row["usage"]["tool_calls"] != 1:
            raise RuntimeError("idempotency run failed")

        def denied(i):
            client = (approver, other)[i % 2]
            suffix = ("", "/events", "/cancel")[(i // 2) % 3]
            response = client.request(
                "POST" if suffix == "/cancel" else "GET", PATH + "/" + run + suffix
            )
            return response.status_code == 404

        blocked = sum(pool.map(denied, range(60)))
    if blocked != 60:
        raise RuntimeError("unexpected isolation response")
    return {
        "same_key_submissions": 10,
        "unique_runs": 1,
        "tool_calls": 1,
        "same_tenant_other_actor_404": 30,
        "other_tenant_404": 30,
    }


def benchmark(buyer, approver, other, terminal):
    clients = (buyer, other)
    report = {
        "workload": "reference synthetic echo; loopback; one tool; one API worker",
        "poll_interval_ms": 50,
        "percentile": "nearest_rank_completed_only",
        "checks": probe(buyer, approver, other, terminal),
    }
    report["stages"] = [stage(clients, n) for n in (1, 5, 10)]
    report["steady_60s"] = stage(clients, 5, duration=60)
    return report
