import html
from pathlib import Path

import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

LOGO = Path(__file__).parent / "images" / "logo.png"
st.set_page_config(page_title="Shadow - Your own PDF RAG Chatbot", page_icon=str(LOGO) if LOGO.exists() else "✦", layout="wide")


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
        for i in range(0, max(len(text) - OVERLAP, 1), SIZE - OVERLAP):
            chunk = text[i:i + SIZE]
            if chunk.strip():
                chunks.append({"page": page_no, "text": chunk})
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
dark = st.session_state.get("dark_mode", False)
bg, side, card, line, text, muted = (
    ("#111319", "#171a22", "#1d212b", "#2e3442", "#e8eaf0", "#9aa2b4") if dark
    else ("#f7f8fa", "#eef0f4", "#ffffff", "#dfe2e8", "#14171f", "#5b6272")
)
st.markdown(f"<style>:root {{ --bg:{bg}; --side:{side}; --card:{card}; --line:{line}; "
            f"--text:{text}; --muted:{muted}; color-scheme:{'dark' if dark else 'light'}; }}</style>",
            unsafe_allow_html=True)
st.markdown("""
<style>
.stApp, [data-testid="stHeader"], [data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] { background:var(--bg); color:var(--text); }
[data-testid="stSidebar"] { background:var(--side); }
.stApp p, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp summary,
[data-testid="stHeader"] button, [data-testid="stSidebar"] button svg { color:var(--text); }
.stButton button, [data-testid="stFileUploaderDropzone"] button {
    background:var(--card); border:1px solid var(--line); color:var(--text); }
.stButton button:disabled { opacity:.45; }
.stButton button[kind="primary"] { background:#3451d1; border-color:#3451d1; }
.stButton button[kind="primary"] p { color:#fff; }
[data-testid="stFileUploaderDropzone"] *, [data-testid="stFileUploaderFile"] * { color:var(--text); }
[data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzoneInstructions"] * { color:var(--muted); }
[data-testid="stFileUploaderFile"], [data-testid="stFileChip"] { background:var(--side); }
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] [data-baseweb] {
    background:var(--card); border-color:var(--line); }
[data-testid="stChatInput"] textarea { color:var(--text); -webkit-text-fill-color:var(--text); caret-color:var(--text); }
[data-testid="stChatInput"] textarea::placeholder { color:var(--muted); -webkit-text-fill-color:var(--muted); }
[data-testid="stExpander"] details, [data-testid="stExpander"] summary { background:var(--card); border-color:var(--line); }
.brand b, .who, .chunk .text, .num, .page, .topbar b,
[data-testid="stSidebar"] label *, [data-testid="stSidebarCollapseButton"] * { color:var(--text); }
[data-testid="stFileUploaderFile"] svg, [data-testid="stFileChip"] svg { color:var(--text); fill:currentColor; }
[data-testid="stFileUploaderFile"] div:has(> svg), [data-testid="stFileChip"] div:has(> svg) { background:var(--line); }
[data-testid="stCheckbox"] label > div:first-of-type:not(:has(p)) { box-shadow:0 0 0 1px var(--muted); }
[data-testid="stChatInputSubmitButton"], [data-testid="stChatInputSubmitButton"] svg { color:var(--muted); }
[data-testid="stAlertContainer"] { background:rgba(52,81,209,.12); border:1px solid rgba(52,81,209,.3); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
    background:rgba(210,60,60,.12); border-color:rgba(210,60,60,.4); }
[data-testid="stAlertContainer"] * { color:var(--text); }
[data-testid="stSpinner"] * { color:var(--text); }
.footer { text-align:center; color:var(--muted); font-size:.8rem; border-top:1px solid var(--line);
          padding-top:.8rem; margin-top:2rem; }
[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
.block-container, [data-testid="stMainBlockContainer"] { max-width: 860px; padding-top: 4rem; }

.brand { display:flex; gap:12px; align-items:center; margin-bottom:1.5rem; }
.logo { width:40px; height:40px; border-radius:10px; background:#3451d1; color:#fff;
        display:flex; align-items:center; justify-content:center; font-size:20px; }
.logo-img { width:40px; height:40px; border-radius:10px; object-fit:contain; }
.brand b { font-size:1.25rem; display:block; line-height:1.2; }
.brand span, .label { font-size:.72rem; font-weight:600; letter-spacing:.06em; color:var(--muted); }

[data-testid="stFileUploaderDropzone"] { background:var(--card); border:1px dashed var(--line); border-radius:14px; }
.stButton button { border-radius:12px; }

.ready { background:rgba(34,160,95,.14); border:1px solid rgba(34,160,95,.4); color:#22a05f; border-radius:10px;
         padding:.6rem .8rem; font-size:.85rem; font-weight:600; }

.topbar { border-bottom:1px solid var(--line); padding-bottom:.8rem; margin-bottom:1.5rem; }
.topbar code { background:none; color:var(--muted); }

.user-row { display:flex; justify-content:flex-end; margin:.5rem 0 1rem; }
.user-msg { background:#2b3040; color:#fff; padding:.8rem 1rem; border-radius:16px;
            max-width:75%; font-weight:500; white-space:pre-wrap; }

[class*="st-key-answer_"] { background:var(--card); border:1px solid var(--line); border-radius:18px;
            padding:1.2rem; box-shadow:0 4px 14px rgba(20,23,31,.05); }
.who { font-weight:700; } .who i { color:#3451d1; font-style:normal; margin-right:6px; }
.who code { background:none; color:var(--muted); font-weight:400; }

.chunk { display:flex; gap:10px; align-items:flex-start; border:1px solid var(--line); border-radius:10px;
         padding:.7rem .8rem; margin-bottom:.5rem; font-size:.85rem; }
.num, .page { font-family:monospace; font-size:.72rem; background:var(--side); border-radius:6px;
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
    if LOGO.exists():
        data = base64.b64encode(LOGO.read_bytes()).decode()
        mark = f'<img class="logo-img" src="data:image/png;base64,{data}" alt="Shadow logo">'
    else:
        mark = '<div class="logo">✦</div>'
    st.markdown(f'<div class="brand">{mark}<div><b>Shadow</b>'
                '<span>YOUR OWN PDF RAG CHATBOT</span></div></div>', unsafe_allow_html=True)
    st.toggle("🌙 Dark mode", key="dark_mode")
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

    st.markdown('<div class="footer">Made with ❤️ from a builder</div>', unsafe_allow_html=True)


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
        st.markdown(f'<div class="who"><i>✦</i>Shadow <code>{html.escape(doc["name"])}</code></div>',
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
