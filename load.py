from pathlib import Path
from pypdf import PdfReader

for pdf in Path("notes").glob("*.pdf"):
    pages = [p.extract_text() or "" for p in PdfReader(pdf).pages]
    print(pdf.name, "|", len(pages), "pages |", sum(map(len, pages)), "characters")
    print(pages[0][:300])