import re
from rank_bm25 import BM25Okapi
from embed_store import collection, embed

def tokenize(text):
    return re.findall(r"\w+", text.lower())

def vector_search(question, n=10):
    results = collection.query(
        query_embeddings=embed([question], "RETRIEVAL_QUERY"),
        n_results=n,
    )
    return results["ids"][0]

def keyword_search(question, data, n=10):
    corpus = [tokenize(d) for d in data["documents"]]
    query = tokenize(question)
    scores = BM25Okapi(corpus).get_scores(query)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [data["ids"][i] for i in ranked if set(query) & set(corpus[i])][:n]

def retrieve(question, k=4):
    data = collection.get()
    if not data["ids"]:
        return [], []
    fused = {}
    for ranking in (vector_search(question), keyword_search(question, data)):
        for rank, chunk_id in enumerate(ranking, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0) + 1 / (60 + rank)
    top = sorted(fused, key=fused.get, reverse=True)[:k]
    position = {chunk_id: i for i, chunk_id in enumerate(data["ids"])}
    docs = [data["documents"][position[c]] for c in top]
    metas = [data["metadatas"][position[c]] for c in top]
    return docs, metas
