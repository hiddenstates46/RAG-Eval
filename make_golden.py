"""python make_golden.py doc.pdf 150  -> golden.jsonl. REVIEW EVERY LINE BY HAND."""
import json, random, sys
from llm import model
from loader import load_pdf

random.seed(42)
spans = []
for p in load_pdf(sys.argv[1]):
    text, i = p["text"], 0
    while i + 200 <= len(text):
        spans.append({"page": p["page"], "start": i, "end": i + 200, "passage": text[i:i + 200]})
        i += 400
random.shuffle(spans)
with open("golden.jsonl", "w") as f:
    for s in spans[:int(sys.argv[2])]:
        s["question"] = model.invoke(
            "Write one specific question answerable only from this passage. Do not copy "
            "its wording and do not say 'the passage'. Return only the question.\n\n"
            + s["passage"]).content.strip()
        f.write(json.dumps(s) + "\n")
