import time
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors
from ingest import load_chunks

load_dotenv()
client = genai.Client()

db = chromadb.PersistentClient(path="chroma_db")
collection = db.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})

def embed(texts, task_type):
    for attempt in range(5):
        try:
            result = client.models.embed_content(
                model="gemini-embedding-001",
                contents=texts,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            return [e.values for e in result.embeddings]
        except errors.APIError as e:
            if e.code not in (429, 503) or attempt == 4:
                raise
            print("Busy or rate limited, waiting 60 seconds...")
            time.sleep(60)

def build_index(batch_size=20):
    chunks = load_chunks()
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        texts = [c["text"] for c in batch]
        collection.upsert(
            ids=[c["id"] for c in batch],
            documents=texts,
            embeddings=embed(texts, "RETRIEVAL_DOCUMENT"),
            metadatas=[{"source": c["source"], "page": c["page"]} for c in batch],
        )
        print(f"Stored {i + len(batch)} of {len(chunks)}")

if __name__ == "__main__":
    build_index()
    question = input("Ask a question about your PDFs: ")
    results = collection.query(
        query_embeddings=embed([question], "RETRIEVAL_QUERY"),
        n_results=3,
    )
    for text, meta in zip(results["documents"][0], results["metadatas"][0]):
        print(f"\n--- {meta['source']} (page {meta['page']}) ---")
        print(text[:300])
