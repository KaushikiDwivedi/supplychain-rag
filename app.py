"""
app.py — Streamlit interface for the Supply Chain RAG assistant.

Run with:
    streamlit run app.py
"""

import os

import streamlit as st

from ingest import ingest_files, get_collection_stats
from rag import ask

st.set_page_config(page_title="Meridian Supply Chain Assistant", layout="wide")

st.title("Meridian Supply Chain Assistant")
st.caption(
    "Upload the supply chain review and procurement policy handbook, "
    "then ask questions in plain English. Answers are grounded in the "
    "uploaded documents, with page-level sources."
)

os.makedirs("data", exist_ok=True)

# --- Upload & Index -----------------------------------------------------
st.header("1. Upload & Index")

uploaded_files = st.file_uploader(
    "Upload one or more PDF files", type=["pdf"], accept_multiple_files=True
)

if st.button("Index documents", type="primary"):
    if not uploaded_files:
        st.warning("Please upload at least one PDF first.")
    else:
        saved_paths = []
        for f in uploaded_files:
            path = os.path.join("data", f.name)
            with open(path, "wb") as out:
                out.write(f.getbuffer())
            saved_paths.append(path)

        with st.spinner("Chunking, embedding, and storing in ChromaDB..."):
            try:
                result = ingest_files(saved_paths)
                st.success(
                    f"{result['files']} files processed, {result['chunks']} chunks stored."
                )
            except Exception as e:
                st.error(f"Indexing failed: {e}")

# Show current collection stats (works even after an app restart, since
# Chroma is persisted to disk)
try:
    stats = get_collection_stats()
    st.info(
        f"Collection **{stats['collection_name']}** currently holds "
        f"**{stats['total_chunks']}** chunks "
        f"(embeddings: {stats['embedding_model']}, LLM: {stats['llm_model']})."
    )
except Exception:
    pass

st.divider()

# --- Ask ------------------------------------------------------------------
st.header("2. Ask a question")

question = st.text_input(
    "Your question",
    placeholder="e.g. Which supplier had the highest spend in Q1, and what was its on-time delivery percentage?",
)
top_k = st.slider("Number of chunks to retrieve (top_k)", min_value=3, max_value=10, value=6)

if st.button("Ask"):
    if not question.strip():
        st.warning("Please type a question first.")
    else:
        with st.spinner("Retrieving context and asking GPT-4o..."):
            try:
                result = ask(question, top_k=top_k)
                st.subheader("Answer")
                st.write(result["answer"])

                st.subheader("Sources")
                if result["sources"]:
                    for s in result["sources"]:
                        st.markdown(f"- **{s['file']}**, page {s['page']}")
                else:
                    st.markdown("_No sources — nothing indexed yet._")
            except Exception as e:
                st.error(f"Something went wrong: {e}")
