"""
rag.py — retrieve relevant chunks from Chroma, build a grounded prompt,
and call a local Ollama model (llama3.1) for the answer.

NOTE: Switched from OpenAI (GPT-4o) to Ollama because the provided OpenAI
API key did not work — this follows the officially approved alternative
shared by the HCLTech Campus Ambassador team.
"""

import chromadb
import ollama

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "supplychain_docs"
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.1"

chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)

SYSTEM_PROMPT = """You are an internal assistant for Meridian Components' \
procurement and supply chain team. Answer only from the context provided \
below. If the context does not contain the answer, reply that the \
information is not available in the uploaded documents — do not guess or \
invent numbers, clauses, or names.

When the question requires combining a fact from one document (e.g. a \
supplier's numbers) with a rule from another (e.g. a policy clause), use \
whichever context chunks apply from either document, and be explicit about \
which document each part of your answer came from."""


def embed_query(question):
    response = ollama.embeddings(model=EMBEDDING_MODEL, prompt=question)
    return response["embedding"]


def retrieve(question, top_k=6):
    """Returns a list of {"text", "file", "page"} for the closest chunks."""
    collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    if collection.count() == 0:
        return []

    query_embedding = embed_query(question)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
    )

    chunks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append({"text": doc, "file": meta["file"], "page": meta["page"]})
    return chunks


def build_context(chunks):
    parts = []
    for c in chunks:
        parts.append(f"[Source: {c['file']}, page {c['page']}]\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def ask(question, top_k=6):
    """
    Runs the full retrieve -> prompt -> answer pipeline.
    Returns {"answer": str, "sources": [{"file":..., "page":...}, ...]}
    """
    chunks = retrieve(question, top_k=top_k)

    if not chunks:
        return {
            "answer": "The information is not available in the uploaded documents "
            "(no documents have been indexed yet).",
            "sources": [],
        }

    context = build_context(chunks)

    user_prompt = f"""Context:
{context}

Question: {question}

Answer the question using only the context above."""

    response = ollama.chat(
        model=LLM_MODEL,
        options={"temperature": 0.1},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    answer = response["message"]["content"]

    # De-duplicate sources (same file+page may appear via multiple chunks)
    seen = set()
    sources = []
    for c in chunks:
        key = (c["file"], c["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"file": c["file"], "page": c["page"]})

    return {"answer": answer, "sources": sources}
