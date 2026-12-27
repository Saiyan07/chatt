from pathlib import Path
from pypdf import PdfReader

SIZE, OVERLAP = 800, 150   # characters

def make_chunks():
    chunks = []
    for pdf in Path("notes").glob("*.pdf"):
        for number, page in enumerate(PdfReader(pdf).pages, start=1):
            text = page.extract_text() or ""
            for start in range(0, len(text), SIZE - OVERLAP):
                chunks.append({"file": pdf.name, "page": number,
                               "text": text[start:start + SIZE]})
    return chunks

if __name__ == "__main__":
    chunks = make_chunks()
    print(len(chunks), "chunks")
    for c in chunks[5:7]:
        print(f"\n--- page {c['page']} ---\n{c['text']}")