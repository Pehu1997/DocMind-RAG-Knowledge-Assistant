from pathlib import Path
from pypdf import PdfReader

CHUNK_SIZE = 1000
OVERLAP = 200

def load_chunks(folder="data"):
    chunks = []
    for pdf in Path(folder).glob("*.pdf"):
        print(f"Reading {pdf.name}")
        reader = PdfReader(pdf)
        for page_no, page in enumerate(reader.pages, start=1):
            text = " ".join((page.extract_text() or "").split())
            if not text:
                continue
            for start in range(0, len(text), CHUNK_SIZE - OVERLAP):
                chunks.append({
                    "id": f"{pdf.name}-p{page_no}-{start}",
                    "text": text[start:start + CHUNK_SIZE],
                    "source": pdf.name,
                    "page": page_no,
                })
                if start + CHUNK_SIZE >= len(text):
                    break
    return chunks

if __name__ == "__main__":
    print("Starting...")
    chunks = load_chunks()
    print(f"Created {len(chunks)} chunks")
    if chunks:
        print(chunks[0])
