import os
import shutil
import uuid
import time
import traceback
from pydantic import BaseModel
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.agents.agent import ask_agent
from google.api_core.exceptions import ResourceExhausted
from app.core.db import get_vector_store
from app.services.service import ingest_pdf

load_dotenv()

class QueryRequest(BaseModel):
    question: str

router = APIRouter(
    prefix="/api/v1/rag",
    tags=["RAG"]
)

UPLOAD_DIR = "data"
Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)


@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        result = ingest_pdf(file)
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Upload failed: {str(e)}"
        )


@router.post("/query")
async def chat_query(request: QueryRequest) -> dict:
    query = request.question
    answer = ask_agent(query)
    return {"answer": answer}
