"""python label.py  -> label labels.csv in the terminal. Saves after every answer."""
import csv

with open("labels.csv", encoding="utf-8-sig", errors="replace", newline="") as f:
    rows = list(csv.DictReader(f))


def save():
    with open("labels.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


for i, r in enumerate(rows, 1):
    if (r["human"] or "").strip() in ("0", "1"):
        continue
    print("\n" + "=" * 70)
    print(f"[{i}/{len(rows)}] QUESTION: {r['question']}")
    for n, chunk in enumerate(r["context"].split(" || "), 1):
        print(f"\n--- context {n} ---\n{chunk}")
    print(f"\n>>> SENTENCE: {r['sentence']}")
    a = ""
    while a not in ("1", "0", "q"):
        a = input("Supported by context? 1=yes 0=no q=quit: ").strip().lower()
    if a == "q":
        break
    r["human"] = a
    save()

print(f"Labelled {sum((r['human'] or '') in ('0', '1') for r in rows)}/{len(rows)}")
