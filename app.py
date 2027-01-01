from pathlib import Path
import streamlit as st
from ingest import load_chunks
from embed_store import collection, embed
from rag import answer

st.title("DocMind")
st.caption("Ask questions about your documents and get cited answers.")

def add_pdf(file):
    name = Path(file.name).name
    Path("data").mkdir(exist_ok=True)
    (Path("data") / name).write_bytes(file.getvalue())
    chunks = [c for c in load_chunks() if c["source"] == name]
    if not chunks:
        return 0
    collection.delete(where={"source": name})
    for i in range(0, len(chunks), 20):
        batch = chunks[i:i + 20]
        texts = [c["text"] for c in batch]
        collection.upsert(
            ids=[c["id"] for c in batch],
            documents=texts,
            embeddings=embed(texts, "RETRIEVAL_DOCUMENT"),
            metadatas=[{"source": c["source"], "page": c["page"]} for c in batch],
        )
    return len(chunks)

with st.sidebar:
    st.header("Add a document")
    st.warning("Public demo: uploads are shared with all visitors. Do not upload private files.")
    file = st.file_uploader("Upload a PDF", type="pdf")
    if file and st.button("Process"):
        with st.spinner("Reading and indexing..."):
            count = add_pdf(file)
        if count:
            st.success(f"Added {count} chunks")
        else:
            st.error("No text found. The PDF may be scanned.")
    st.write(f"Chunks stored: {collection.count()}")

if "history" not in st.session_state:
    st.session_state.history = []

def show(message):
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        if message.get("sources"):
            with st.expander("Retrieved passages"):
                for source in message["sources"]:
                    st.text(source)

for message in st.session_state.history:
    show(message)

question = st.chat_input("Ask a question about your documents")
if question:
    user_message = {"role": "user", "text": question}
    st.session_state.history.append(user_message)
    show(user_message)
    with st.spinner("Searching..."):
        reply, sources = answer(question)
    bot_message = {"role": "assistant", "text": reply, "sources": sources}
    st.session_state.history.append(bot_message)
    show(bot_message)

