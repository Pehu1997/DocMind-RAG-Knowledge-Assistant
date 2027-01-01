# DocMind: RAG Knowledge Assistant

Ask questions about PDF documents and get answers with page citations.

## Features
- Hybrid search (vector + BM25, merged with Reciprocal Rank Fusion)
- Cited answers, with instructions to say when the answer is not found
- Retry and model fallback
- Retrieval evaluation script

## Tech stack
Python, Gemini API, ChromaDB, Streamlit

## Retrieval results (15 AI-generated questions, small test set)
| Method  | Hit@4 | MRR  |
|---------|-------|------|
| Vector  | 93%   | 0.71 |
| Keyword | 93%   | 0.82 |
| Hybrid  | 100%  | 0.88 |

## Run locally
1. pip install -r requirements.txt
2. Create a .env file containing GEMINI_API_KEY=your_key
3. Put PDFs in the data folder
4. python embed_store.py
5. streamlit run app.py

## App link
https://docmind-rag-knowledge-assistant-9a849r5nzds9cappdmxahe8.streamlit.app/
