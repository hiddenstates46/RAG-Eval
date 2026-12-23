"""python bench.py https://YOUR-URL  (uses golden.jsonl)"""
import json, os, sys, time
import numpy as np
import requests

# USD; check current pricing pages before quoting these
IN = float(os.getenv("PRICE_IN_PER_M", 0.15))
OUT = float(os.getenv("PRICE_OUT_PER_M", 0.60))
RERANK = float(os.getenv("PRICE_RERANK_PER_1K", 2.0))

qs = [json.loads(line)["question"] for line in open("golden.jsonl")][:100]
lat, cost = [], []
for q in qs:
    t = time.perf_counter()
    r = requests.post(sys.argv[1] + "/ask", json={"question": q}, timeout=300)
    r.raise_for_status()
    lat.append(time.perf_counter() - t)
    u = r.json()["usage"]
    cost.append((u["input_tokens"] * IN + u["output_tokens"] * OUT) / 1e6 + RERANK / 1000)
    time.sleep(float(os.getenv("SLEEP", 0)))
print(f"n={len(qs)} p50={np.percentile(lat, 50):.2f}s p95={np.percentile(lat, 95):.2f}s "
      f"cost/1k=${1000 * np.mean(cost):.2f} (excl. Cloud Run compute)")
