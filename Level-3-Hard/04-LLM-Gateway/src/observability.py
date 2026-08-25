"""Observability — structured JSONL logging of every gateway request:
model used, latency, tokens, cost, cache hit/miss, and whether a fallback
was triggered."""
import json
import os
import time

LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "gateway_log.jsonl")


def log_request(record: dict):
    record["timestamp"] = time.time()
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def summarize():
    if not os.path.exists(LOG_PATH):
        return {"total_requests": 0}
    with open(LOG_PATH) as f:
        records = [json.loads(line) for line in f]
    if not records:
        return {"total_requests": 0}
    return {
        "total_requests": len(records),
        "cache_hit_rate": round(sum(r.get("cache_hit", False) for r in records) / len(records), 3),
        "fallback_rate": round(sum(r.get("fallback_used", False) for r in records) / len(records), 3),
        "total_estimated_cost": round(sum(r.get("estimated_cost", 0) for r in records), 6),
        "avg_latency_ms": round(sum(r.get("latency_ms", 0) for r in records) / len(records), 1),
        "requests_by_model": {
            m: sum(1 for r in records if r.get("model_used") == m)
            for m in set(r.get("model_used") for r in records if r.get("model_used"))
        },
    }
