import json
from embed_store import collection
from hybrid import vector_search, keyword_search, retrieve

with open("eval_set.json", encoding="utf-8-sig") as f:
    tests = json.load(f)

data = collection.get()
meta_of = dict(zip(data["ids"], data["metadatas"]))
ranks = {"Vector": [], "Keyword": [], "Hybrid": []}

for t in tests:
    q, target = t["question"], (t["source"], t["page"])
    found = {
        "Vector": [meta_of[i] for i in vector_search(q, 4)],
        "Keyword": [meta_of[i] for i in keyword_search(q, data, 4)],
        "Hybrid": retrieve(q, 4)[1],
    }
    for name, metas in found.items():
        pages = [(m["source"], m["page"]) for m in metas]
        ranks[name].append(pages.index(target) + 1 if target in pages else 0)

print(f"{len(tests)} questions")
for name, r in ranks.items():
    hit = sum(1 for x in r if x) / len(r)
    mrr = sum(1 / x for x in r if x) / len(r)
    print(f"{name:8} Hit@4: {hit:.0%}   MRR: {mrr:.2f}")
