"""
python eval_detector.py dump    -> labels.csv (fill 'human': 1 supported, 0 not)
python eval_detector.py score
"""
import csv, json, os, sys

if sys.argv[1] == "dump":
    if os.path.exists("labels.csv"):
        sys.exit("labels.csv already exists. Rename it first so your labels are not lost.")
    from embedder import retrieve
    from llm import generate_answer
    from hallucination import score_answer

    with open("golden.jsonl") as g:
        questions = [json.loads(line)["question"] for line in g][:30]
    with open("labels.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["question", "sentence", "context", "model", "human"])
        for q in questions:
            chunks = retrieve(q, "info", 5)
            report = score_answer(generate_answer(q, chunks), chunks)
            for s in report.sentence_labels:
                w.writerow([q, s["sentence"], " || ".join(chunks), s["label"], ""])
    print("Wrote labels.csv")
else:
    with open("labels.csv", encoding="utf-8-sig", errors="replace") as f:
        rows = list(csv.DictReader(f))
    bad = [i + 2 for i, r in enumerate(rows) if r["human"].strip() not in ("0", "1")]
    if bad:
        sys.exit(f"Fill 'human' with 0 or 1. Missing or invalid in rows: {bad[:10]}")
    pred = [r["model"] != "ENTAILMENT" for r in rows]
    true = [r["human"].strip() == "0" for r in rows]
    tp = sum(p and t for p, t in zip(pred, true))
    print(f"n={len(rows)} flagged={sum(pred)} unsupported={sum(true)} "
          f"precision={tp / max(sum(pred), 1):.2f} recall={tp / max(sum(true), 1):.2f}")
