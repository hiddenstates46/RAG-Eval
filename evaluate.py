"""
python evaluate.py retrieval doc.pdf      # dense/bm25/hybrid x rerank
python evaluate.py ablation doc.pdf       # chunk size x overlap (hybrid, no rerank)
python evaluate.py faithfulness           # on collection eval_500_50
"""
import json, sys

gold = [json.loads(line) for line in open("golden.jsonl")]


def is_hit(chunk, g):
    m = chunk["meta"]
    if m["page"] != g["page"]:
        return False
    a, b = m["start_index"], m["start_index"] + len(chunk["text"])
    return min(b, g["end"]) - max(a, g["start"]) >= 0.5 * (g["end"] - g["start"])


def metrics(rankings):
    ranks = [next((i + 1 for i, c in enumerate(r) if is_hit(c, g)), None)
             for r, g in zip(rankings, gold)]
    n = len(ranks)
    return (sum(x is not None for x in ranks) / n,
            sum(x is not None and x <= 5 for x in ranks) / n,
            sum(1 / x for x in ranks if x) / n)


def index(pdf, size, overlap):
    from embedder import build_collection
    from loader import chunk_text, load_pdf
    name = f"eval_{size}_{overlap}"
    build_collection(chunk_text(load_pdf(pdf), size, overlap), name)
    return name


cmd = sys.argv[1]
if cmd == "retrieval":
    from embedder import candidates, rerank
    name = index(sys.argv[2], 500, 50)
    print("| retriever | rerank | recall@20 | hit@5 | MRR@20 |\n|---|---|---|---|---|")
    for mode in ("dense", "bm25", "hybrid"):
        cands = [candidates(g["question"], name, mode) for g in gold]
        for rr in (False, True):
            r = [rerank(g["question"], c, 20) for g, c in zip(gold, cands)] if rr else cands
            rec, hit, mrr = metrics(r)
            print(f"| {mode} | {'yes' if rr else 'no'} | {rec:.3f} | {hit:.3f} | {mrr:.3f} |", flush=True)
elif cmd == "ablation":
    from embedder import candidates
    print("| chunk | overlap | recall@20 | hit@5 | MRR@20 |\n|---|---|---|---|---|")
    for size in (300, 500, 1000):
        for overlap in (0, 50, 100):
            name = index(sys.argv[2], size, overlap)
            rec, hit, mrr = metrics([candidates(g["question"], name) for g in gold])
            print(f"| {size} | {overlap} | {rec:.3f} | {hit:.3f} | {mrr:.3f} |", flush=True)
elif cmd == "faithfulness":
    from pipeline import qa_score
    res = [qa_score(g["question"], "eval_500_50") for g in gold]
    ans = [r for r in res if r["verdict"] != "refusal"]
    n = max(len(ans), 1)
    print(f"questions={len(res)} refusal_rate={1 - len(ans) / len(res):.3f}")
    for v in ("grounded", "mostly_grounded", "hallucinated"):
        print(f"{v}={sum(r['verdict'] == v for r in ans) / n:.3f}")
    print(f"mean_faithfulness={sum(r['confidence'] for r in ans) / n:.3f}")
