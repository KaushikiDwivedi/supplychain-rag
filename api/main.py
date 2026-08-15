"""
api/main.py — optional FastAPI backend (bonus marks).

Run with:
    uvicorn api.main:app --reload

Then open http://localhost:8000/docs
"""

import os
import shutil
import sys

from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel

# Allow importing ingest.py / rag.py from the project root when running
# uvicorn from inside api/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingest import ingest_files, get_collection_stats  # noqa: E402
from rag import ask  # noqa: E402

app = FastAPI(title="Supply Chain RAG API")


class AskRequest(BaseModel):
    question: str
    top_k: int = 6


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(...)):
    os.makedirs("data", exist_ok=True)
    saved_paths = []
    for f in files:
        path = os.path.join("data", f.filename)
        with open(path, "wb") as out:
            shutil.copyfileobj(f.file, out)
        saved_paths.append(path)

    result = ingest_files(saved_paths)
    return result


@app.post("/ask")
async def ask_endpoint(req: AskRequest):
    result = ask(req.question, top_k=req.top_k)
    return result


@app.get("/stats")
async def stats():
    return get_collection_stats()
