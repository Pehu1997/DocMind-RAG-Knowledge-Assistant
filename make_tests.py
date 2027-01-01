import json
import random
import time
from embed_store import collection
from rag import generate

data = collection.get()
items = [(d, m) for d, m in zip(data["documents"], data["metadatas"]) if len(d) > 300]
random.seed(42)

tests = []
for text, meta in random.sample(items, min(15, len(items))):
    question = generate(
        "Write one specific question that the passage below answers. "
        "It must make sense to someone who has not seen the passage. "
        "Use your own wording. Return only the question.\n\n" + text
    ).strip()
    if "models are busy" not in question:
        tests.append({"question": question, "source": meta["source"], "page": meta["page"]})
        print(question)
    time.sleep(6)

with open("eval_set.json", "w", encoding="utf-8") as f:
    json.dump(tests, f, indent=2)
print(f"Saved {len(tests)} questions")
