import io
import os
from functools import lru_cache

from docx import Document as DocxDocument
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.core.config import get_settings


@lru_cache
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load and cache the Hugging Face embedding model once in memory."""
    settings = get_settings()
    return HuggingFaceEmbeddings(
        model_name=settings.hf_embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def extract_text_from_bytes(filename: str, raw_bytes: bytes) -> str:
    """Parse raw text from an uploaded PDF or DOCX file."""
    settings = get_settings()
    if not filename or not raw_bytes:
        return ""

    if len(raw_bytes) > settings.max_file_bytes:
        raise ValueError(f"{filename} exceeds the 10 MB file limit.")

    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif ext == ".docx":
        doc = DocxDocument(io.BytesIO(raw_bytes))
        text = "\n".join(p.text for p in doc.paragraphs)
    else:
        raise ValueError("Only PDF and DOCX files are supported.")

    return text.strip()


def build_session_vectorstore(
    resume_text: str = "", jd_text: str = ""
) -> FAISS | None:
    """Chunk resume & JD text and index them in a session-scoped FAISS vector store."""
    documents: list[Document] = []

    if resume_text:
        documents.append(
            Document(page_content=resume_text, metadata={"source": "resume"})
        )
    if jd_text:
        documents.append(
            Document(page_content=jd_text, metadata={"source": "job_description"})
        )

    if not documents:
        return None

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    return FAISS.from_documents(chunks, get_embeddings())


def retrieve_relevant_context(
    vectorstore: FAISS | None, query: str, k: int = 4
) -> str:
    """Retrieve the top-k most relevant resume/JD snippets for the current question."""
    if vectorstore is None:
        return "No resume or job description uploaded."

    results = vectorstore.similarity_search(query, k=k)
    formatted_chunks = [
        f"[{doc.metadata.get('source', 'context').upper()}]: {doc.page_content}"
        for doc in results
    ]
    return "\n\n".join(formatted_chunks)