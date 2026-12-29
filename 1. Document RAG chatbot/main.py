import os
import tempfile
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
import uvicorn

from core.document_loader import answer_question, build_vectorstore, load_and_split_pdf

load_dotenv()

app = FastAPI(
    title="Document RAG Chatbot API",
    description="FastAPI backend for uploading PDFs and querying them via RAG.",
    version="0.1.0",
)


class AppState:
    def __init__(self) -> None:
        self.vectorstore = None
        self.filename: Optional[str] = None
        self.chunks_count: int = 0


state = AppState()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to ask about the uploaded PDF.")


class QueryResponse(BaseModel):
    hypothetical_answer: str
    answer: str
    sources: List[str]


class UploadResponse(BaseModel):
    message: str
    filename: str
    chunks: int


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "document_loaded": state.vectorstore is not None,
        "filename": state.filename,
        "chunks": state.chunks_count,
    }


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    tmp_path = None
    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(contents)
            tmp_path = tmp_file.name

        chunks = load_and_split_pdf(tmp_path)
        if not chunks:
            raise HTTPException(status_code=400, detail="Could not extract text from the uploaded PDF.")

        state.vectorstore = build_vectorstore(chunks)
        state.filename = file.filename
        state.chunks_count = len(chunks)

        return UploadResponse(
            message="PDF processed and indexed successfully.",
            filename=file.filename,
            chunks=len(chunks),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/query", response_model=QueryResponse)
def query_document(payload: QueryRequest):
    if state.vectorstore is None:
        raise HTTPException(
            status_code=400,
            detail="No PDF has been uploaded yet. Please upload a PDF first.",
        )

    try:
        hypothetical_answer, answer, sources = answer_question(state.vectorstore, payload.question)
        return QueryResponse(
            hypothetical_answer=hypothetical_answer,
            answer=answer,
            sources=sources,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {exc}") from exc


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
