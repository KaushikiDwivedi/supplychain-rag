"""
ingest.py — load PDFs, chunk them, embed with a local Ollama model, and
store in a persisted ChromaDB collection.

NOTE: This project originally used OpenAI (text-embedding-3-small +
GPT-4o) as required by the assignment spec. Since the provided OpenAI API
key did not work, we switched to Ollama (local, free, no API key needed)
per the officially approved alternative shared by the HCLTech Campus
Ambassador team.

Requires Ollama running locally (https://ollama.com) with these models
pulled:
    ollama pull nomic-embed-text
    ollama pull llama3.1

Usage (from command line, for a quick manual test):
    python ingest.py data/file1.pdf data/file2.pdf

Usage (from app.py / api):
    from ingest import ingest_files
    result = ingest_files(["data/a.pdf", "data/b.pdf"])
"""

import os
import uuid

import chromadb
import ollama
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "supplychain_docs"
EMBEDDING_MODEL = "nomic-embed-text"

# Chunk size / overlap chosen per assignment spec: 800-1200 chars with
# 100-200 overlap. We use the top of that range because the source PDFs
# contain tables (scorecards, rate tables) that lose their shape when
# split too aggressively — a larger chunk keeps a whole table together.
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150

chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)


def extract_pages(pdf_path):
    """Returns a list of (page_number, text) tuples, 1-indexed."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((i, text))
    return pages


def chunk_pages(pages, file_name):
    """
    Chunks each page's text and tags every chunk with its source file and
    page number so we can cite it later.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for page_num, text in pages:
        pieces = splitter.split_text(text)
        for piece in pieces:
            chunks.append(
                {
                    "text": piece,
                    "file": file_name,
                    "page": page_num,
                }
            )
    return chunks


def embed_texts(texts):
    """Embeds a list of strings using a local Ollama embedding model."""
    embeddings = []
    for text in texts:
        response = ollama.embeddings(model=EMBEDDING_MODEL, prompt=text)
        embeddings.append(response["embedding"])
    return embeddings


def ingest_files(file_paths):
    """
    Ingests one or more PDF file paths into the persisted Chroma collection.
    Returns a dict like {"files": 2, "chunks": 96}.
    """
    collection = chroma_client.get_or_create_collection(COLLECTION_NAME)

    all_chunks = []
    for path in file_paths:
        file_name = os.path.basename(path)
        pages = extract_pages(path)
        if not pages:
            raise ValueError(
                f"No extractable text in {file_name}. "
                "It may be a scanned/image PDF — OCR is out of scope."
            )
        all_chunks.extend(chunk_pages(pages, file_name))

    if not all_chunks:
        return {"files": len(file_paths), "chunks": 0}

    texts = [c["text"] for c in all_chunks]
    embeddings = embed_texts(texts)
    ids = [str(uuid.uuid4()) for _ in all_chunks]
    metadatas = [{"file": c["file"], "page": c["page"]} for c in all_chunks]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    return {"files": len(file_paths), "chunks": len(all_chunks)}


def get_collection_stats():
    collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    return {
        "collection_name": COLLECTION_NAME,
        "total_chunks": collection.count(),
        "embedding_model": EMBEDDING_MODEL,
        "llm_model": "llama3.1 (via Ollama)",
    }


if __name__ == "__main__":
    import sys

    paths = sys.argv[1:]
    if not paths:
        paths = [
            "data/Meridian_Supply_Chain_Review_Q1_FY2025-26.pdf",
            "data/Meridian_Procurement_Policy_Handbook_v4.2.pdf",
        ]
    result = ingest_files(paths)
    print(result)
