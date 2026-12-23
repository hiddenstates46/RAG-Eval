"""python latency.py [n]  -> per-stage latency on golden.jsonl (collection 'info')"""
import json, sys, time
import numpy as np
from embedder import candidates, rerank
from llm import generate_answer
from hallucination import score_answer

n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
with open("golden.jsonl") as f:
    qs = [json.loads(line)["question"] for line in f][:n]
times = {s: [] for s in ("retrieve", "rerank", "llm", "nli")}


def timed(stage, fn, *args):
    t = time.perf_counter()
    out = fn(*args)
    times[stage].append(time.perf_counter() - t)
    return out


candidates(qs[0], "info")  # warm-up, not timed
for q in qs:
    cands = timed("retrieve", candidates, q, "info")
    chunks = [c["text"] for c in timed("rerank", rerank, q, cands, 5)]
    answer = timed("llm", generate_answer, q, chunks)
    timed("nli", score_answer, answer, chunks)
    time.sleep(7)  # stay under the Cohere trial rate limit

times["total, no check"] = [sum(x) for x in zip(times["retrieve"], times["rerank"], times["llm"])]
times["total, with check"] = [a + b for a, b in zip(times["total, no check"], times["nli"])]
print(f"n={len(qs)}\n| stage | p50 (s) | p95 (s) |\n|---|---|---|")
for s, v in times.items():
    print(f"| {s} | {np.percentile(v, 50):.2f} | {np.percentile(v, 95):.2f} |")
