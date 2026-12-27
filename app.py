import html

import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Shadow - Your own PDF RAG Chatbot", page_icon="images/logo.png", layout="wide")


# ---------------------------------------------------------------
# BACKEND: the RAG pipeline
# ---------------------------------------------------------------
SIZE, OVERLAP = 800, 150          # chunk size and overlap, in characters
TOP_K = 3                         # passages given to the model
MODEL = "openai/gpt-oss-20b"


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def process_pdf(file):
    """Chunk and embed the PDF. Return (index, chunk_count, page_count)."""
    reader = PdfReader(file)
    chunks = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for i in range(0, len(text), SIZE - OVERLAP):
            chunks.append({"page": page_no, "text": text[i:i + SIZE]})
    vectors = None
    if chunks:
        vectors = load_model().encode([c["text"] for c in chunks], normalize_embeddings=True)
    return (chunks, vectors), len(chunks), len(reader.pages)


def answer_question(question, index):
    """Retrieve, then generate. Return (answer, sources)."""
    chunks, vectors = index
    scores = vectors @ load_model().encode(question, normalize_embeddings=True)
    sources = [chunks[i] for i in scores.argsort()[::-1][:TOP_K]]
    context = "\n\n".join(f"[page {c['page']}] {c['text']}" for c in sources)

    prompt = f"""You are a study assistant. Read the context and answer the question.
Explain the reason in 2 to 3 sentences, using facts from the context.
Cite page numbers. The wording in the context may differ from the question.
Only if the context is about a different topic, reply "I don't know".

Context:
{context}
Question: {question}"""

    client = Groq(api_key=st.secrets["GROQ_API_KEY"])
    reply = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}])
    return reply.choices[0].message.content, sources


# ---------------------------------------------------------------
# STYLES
# ---------------------------------------------------------------
st.markdown("""
<style>
[data-testid="stSidebar"] { border-right: 1px solid #dfe2e8; }
.block-container, [data-testid="stMainBlockContainer"] { max-width: 860px; padding-top: 4rem; }

.brand { display:flex; gap:12px; align-items:center; margin-bottom:1.5rem; }
.logo { width:40px; height:40px; border-radius:10px; background:#3451d1; color:#fff;
        display:flex; align-items:center; justify-content:center; font-size:20px; }
.brand b { font-size:1.25rem; display:block; line-height:1.2; }
.brand span, .label { font-size:.72rem; font-weight:600; letter-spacing:.06em; color:#5b6272; }

[data-testid="stFileUploaderDropzone"] { background:#fff; border:1px dashed #b9bfcc; border-radius:14px; }
.stButton button { border-radius:12px; }

.ready { background:#e3f4ea; border:1px solid #bfe3cd; color:#17774a; border-radius:10px;
         padding:.6rem .8rem; font-size:.85rem; font-weight:600; }

.topbar { border-bottom:1px solid #dfe2e8; padding-bottom:.8rem; margin-bottom:1.5rem; }
.topbar code { background:none; color:#5b6272; }

.user-row { display:flex; justify-content:flex-end; margin:.5rem 0 1rem; }
.user-msg { background:#14171f; color:#fff; padding:.8rem 1rem; border-radius:16px;
            max-width:75%; font-weight:500; white-space:pre-wrap; }

[class*="st-key-answer_"] { background:#fff; color:#14171f; border:1px solid #e1e4ea; border-radius:18px;
            padding:1.2rem; box-shadow:0 4px 14px rgba(20,23,31,.05); }
.who { font-weight:700; } .who i { color:#3451d1; font-style:normal; margin-right:6px; }
.who code { background:none; color:#7a8090; font-weight:400; }

.chunk { display:flex; gap:10px; align-items:flex-start; border:1px solid #e1e4ea; border-radius:10px;
         padding:.7rem .8rem; margin-bottom:.5rem; font-size:.85rem; }
.num, .page { font-family:monospace; font-size:.72rem; background:#eef0f4; color:#14171f; border-radius:6px;
              padding:2px 7px; white-space:nowrap; }
.chunk .text { flex:1; }

[class*="st-key-chip_"] button { border-radius:999px; font-size:.85rem; }
[data-testid="stBottomBlockContainer"] { max-width:860px; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------
# STATE
# ---------------------------------------------------------------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("doc", None)   # {"name", "index", "chunks", "pages"}


def clear_chat():
    st.session_state.messages = []


def ask(question):
    st.session_state.pending = question


# ---------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">✦</div><div><b>Folio</b>'
                '<span>PDF RAG CHATBOT</span></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="label">SOURCE DOCUMENT · PDF ONLY</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Source document", type="pdf", label_visibility="collapsed")

    if st.button("✦ Process PDF", type="primary", width="stretch", disabled=uploaded is None):
        with st.spinner("Indexing..."):
            try:
                index, n_chunks, n_pages = process_pdf(uploaded)
            except Exception as e:
                st.error(f"Could not read this PDF: {e}")
            else:
                if n_chunks == 0:
                    st.error("No text found. A scanned PDF needs OCR first.")
                else:
                    st.session_state.doc = {"name": uploaded.name, "index": index,
                                            "chunks": n_chunks, "pages": n_pages}
                    clear_chat()

    st.button("🗑 Clear Chat", width="stretch", on_click=clear_chat)

    doc = st.session_state.doc
    if doc:
        st.markdown(f'<div class="ready">● Knowledge Base Ready ({doc["chunks"]} chunks)</div>',
                    unsafe_allow_html=True)


# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------
info = f'<code>{html.escape(doc["name"])} · {doc["pages"]} pages</code>' if doc else ""
st.markdown(f'<div class="topbar"><b>Document chat</b> {info}</div>', unsafe_allow_html=True)

question = st.chat_input("Ask a question about your PDF...", disabled=doc is None)
question = question or st.session_state.pop("pending", None)

if question and doc:
    with st.spinner("Searching your document..."):
        try:
            answer, sources = answer_question(question, doc["index"])
        except Exception as e:
            st.error(f"Could not get an answer: {e}")
        else:
            st.session_state.messages.append({"q": question, "a": answer, "sources": sources})

if not doc:
    st.info("Upload a PDF in the sidebar and click **Process PDF** to start.")

for i, m in enumerate(st.session_state.messages):
    st.markdown(f'<div class="user-row"><div class="user-msg">{html.escape(m["q"])}</div></div>',
                unsafe_allow_html=True)
    with st.container(key=f"answer_{i}"):
        st.markdown(f'<div class="who"><i>✦</i>Folio <code>{html.escape(doc["name"])}</code></div>',
                    unsafe_allow_html=True)
        st.markdown(m["a"])
        with st.expander(f'View Retrieved Sources ({len(m["sources"])} chunks)'):
            for n, s in enumerate(m["sources"], start=1):
                text = html.escape(" ".join(s["text"].split())[:300])
                st.markdown(f'<div class="chunk"><span class="num">{n:02d}</span>'
                            f'<span class="text">{text}</span>'
                            f'<span class="page">Page {s["page"]}</span></div>',
                            unsafe_allow_html=True)

if doc:
    suggestions = ["What problem does this document address?", "What are the limitations?"]
    for i, (col, s) in enumerate(zip(st.columns(2), suggestions)):
        col.button(s, key=f"chip_{i}", on_click=ask, args=(s,))
    st.caption("Answers are based on passages retrieved from your PDF. Check the sources.")
