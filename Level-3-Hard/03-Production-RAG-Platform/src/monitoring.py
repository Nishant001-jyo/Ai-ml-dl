"""Monitoring — logs every query with latency and pipeline stats to a JSONL
file, the seed of real observability (roadmap section 16: LLMOps)."""
import json
import os
import time

LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "query_log.jsonl")


class Timer:
    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed_ms = round((time.time() - self.start) * 1000, 1)


def log_query(record):
    record["timestamp"] = time.time()
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def summarize_logs():
    if not os.path.exists(LOG_PATH):
        return {"total_queries": 0}
    with open(LOG_PATH) as f:
        records = [json.loads(line) for line in f]
    if not records:
        return {"total_queries": 0}
    avg_latency = sum(r.get("latency_ms", 0) for r in records) / len(records)
    return {"total_queries": len(records), "avg_latency_ms": round(avg_latency, 1)}
