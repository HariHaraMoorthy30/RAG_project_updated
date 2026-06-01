import os
import shutil
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.core.db import get_vector_store

load_dotenv()

COLLECTION_NAME = "hr_support_desk"
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))


def ingest_pdf(uploaded_file, save_folder="data"):
    """
    Ingests a PDF file, splits it into chunks, and stores embeddings into vector DB.

    Args:
        uploaded_file: Streamlit/FastAPI UploadFile
        save_folder: Folder to save uploaded PDFs
    """
    os.makedirs(save_folder, exist_ok=True)
    file_path = os.path.join(save_folder, uploaded_file.filename)

    with open(file_path, "wb") as f:
        shutil.copyfileobj(uploaded_file.file, f)

    print(f"Ingestion started for {uploaded_file.filename}")

    loader = PyPDFLoader(file_path)
    docs = loader.load()
    print(f"Pages: {len(docs)}")

    for doc in docs:
        doc.metadata.update({
            "source": file_path,
            "filename": uploaded_file.filename,
            "document_extension": "pdf",
            "page": doc.metadata.get("page"),
            "last_updated": os.path.getmtime(file_path)
        })

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(docs)
    print(f"Total chunks created: {len(chunks)}")

    vector_store = get_vector_store(collection_name=COLLECTION_NAME, pre_delete_collection=True)

    ids = [
        f"{chunk.metadata['filename']}_page{chunk.metadata.get('page', 0)}_{i}"
        for i, chunk in enumerate(chunks)
    ]
    vector_store.add_documents(chunks, ids=ids)

    print(f"====== Ingestion Completed Successfully for {uploaded_file.filename} ======")
    return {"status": "success", "filename": uploaded_file.filename, "total_chunks": len(chunks)}
