import base64
import binascii
import importlib.util
import logging
import os

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pydantic import BaseModel
from pypdf import PdfReader

load_dotenv()

logger = logging.getLogger("friday_rag")
logging.basicConfig(level=logging.INFO)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "documents")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
]

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".csv"}
if importlib.util.find_spec("xlrd") is not None:
    ALLOWED_EXTENSIONS.add(".xls")

_raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
ALLOWED_ORIGINS = (
    ["*"]
    if _raw_origins == "*"
    else [origin.strip() for origin in _raw_origins.split(",") if origin.strip()]
)

app = FastAPI(title="F.R.I.D.A.Y RAG Assistant")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

_vectorstore = None


def _require_api_key() -> str:
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        logger.error("GOOGLE_API_KEY is missing or empty.")
        raise HTTPException(
            status_code=500,
            detail="Server configuration error: GOOGLE_API_KEY is not set.",
        )
    return api_key


def _get_vectorstore() -> Chroma:
    global _vectorstore
    _require_api_key()
    if _vectorstore is None:
        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        _vectorstore = Chroma(
            collection_name="rag_documents",
            embedding_function=embeddings,
            persist_directory=CHROMA_DIR,
        )
    return _vectorstore


def _find_ui_file(filename: str) -> str:
    for folder in ("streamlit", "Streamlit"):
        candidate = os.path.join(BASE_DIR, folder, filename)
        if os.path.exists(candidate):
            return candidate
    return os.path.join(BASE_DIR, "streamlit", filename)


def _extract_content_text(content) -> str:
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return content if isinstance(content, str) else str(content)


class AskRequest(BaseModel):
    question: str
    mode: str = "auto"
    model: str = "gemini-3.5-flash-lite"
    history: list[dict] = []


class UploadRequest(BaseModel):
    filename: str
    content_base64: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    path = _find_ui_file("index.html")
    if not os.path.exists(path):
        logger.error("UI file not found at %s", path)
        raise HTTPException(status_code=500, detail="UI file not found.")
    with open(path, "r", encoding="utf-8") as f:
        html = f.read().replace("__API_BASE__", "")
    return html


@app.get("/friday_icon.jpg")
def serve_icon():
    icon_path = _find_ui_file("friday_icon.jpg")
    if os.path.exists(icon_path):
        return FileResponse(icon_path)
    raise HTTPException(status_code=404, detail="Icon not found")


@app.post("/upload")
def upload_file(body: UploadRequest):
    raw_name = (body.filename or "").replace("\\", "/").strip()
    filename = os.path.basename(raw_name) or "uploaded.pdf"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed}.",
        )

    b64_payload = (body.content_base64 or "").strip()
    if not b64_payload:
        raise HTTPException(status_code=400, detail="Empty file payload.")
    if "," in b64_payload and b64_payload.startswith("data:"):
        b64_payload = b64_payload.split(",", 1)[1]

    # Quick upper-bound check before decoding large payloads
    if len(b64_payload) > int(MAX_UPLOAD_BYTES * 4 / 3) + 4:
        raise HTTPException(status_code=413, detail="File exceeds the 20 MB upload limit.")

    try:
        file_bytes = base64.b64decode(b64_payload, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="Invalid base64 file content.")

    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds the 20 MB upload limit.")

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(UPLOAD_DIR, filename)

    try:
        with open(file_path, "wb") as f:
            f.write(file_bytes)

        if ext == ".pdf":
            reader = PdfReader(file_path)
            docs = [
                Document(
                    page_content=(page.extract_text() or "").strip(),
                    metadata={"source": filename, "page": i},
                )
                for i, page in enumerate(reader.pages)
            ]
        elif ext == ".docx":
            import docx2txt

            text = (docx2txt.process(file_path) or "").strip()
            docs = [Document(page_content=text, metadata={"source": filename})]
        elif ext in (".xlsx", ".xls"):
            sheets = pd.read_excel(file_path, sheet_name=None)
            docs = [
                Document(
                    page_content=f"Sheet: {sheet_name}\n{df.to_string(index=False)}".strip(),
                    metadata={"source": filename, "sheet": sheet_name},
                )
                for sheet_name, df in sheets.items()
                if not df.empty
            ]
        else:  # .csv
            df = pd.read_csv(file_path, encoding_errors="replace")
            docs = (
                [Document(page_content=df.to_string(index=False).strip(), metadata={"source": filename})]
                if not df.empty
                else []
            )

        docs = [doc for doc in docs if doc.page_content and doc.page_content.strip()]
        if not docs:
            raise HTTPException(
                status_code=400,
                detail=f"No readable text content found in '{filename}'.",
            )

        vectorstore = _get_vectorstore()
        vectorstore.add_documents(docs)
    except HTTPException:
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        raise
    except Exception:
        logger.exception("Failed to upload or index '%s'", filename)
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process or index '{filename}'.",
        )

    return {"message": f"Uploaded & indexed {filename} ({len(docs)} pages/chunks)."}


@app.post("/ask")
def ask(body: AskRequest):
    question = (body.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    mode = body.mode or "auto"
    model_name = (body.model or FALLBACK_MODELS[0]).strip()
    history = body.history if isinstance(body.history, list) else []

    try:
        vectorstore = _get_vectorstore()
        k_val = 4 if mode == "research" else 2
        retriever = vectorstore.as_retriever(search_kwargs={"k": k_val})
        docs = retriever.invoke(question)
    except HTTPException:
        raise
    except Exception:
        logger.exception("Retriever query failed")
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve context from the knowledge base.",
        )

    context = "\n\n".join(doc.page_content for doc in docs if doc.page_content)

    total_chars = len(context)
    total_letters = sum(1 for c in context if c.isalpha())
    total_words = len(context.split())
    total_lines = len([ln for ln in context.splitlines() if ln.strip()])
    stats_text = (
        f"Retrieved Context Stats: {total_chars} characters, "
        f"{total_letters} letters, {total_words} words, {total_lines} non-empty lines."
    )

    history_text = "\n".join(
        f"{str((m or {}).get('role') or 'user').capitalize()}: {(m or {}).get('content') or ''}"
        for m in history[-6:]
        if isinstance(m, dict)
    )

    instruction = (
        "Provide a detailed, step-by-step explanation."
        if mode == "reason"
        else "Answer concisely and accurately."
    )
    prompt = (
        f"You are F.R.I.D.A.Y, an AI assistant. {instruction} "
        "If the user is just greeting or chatting (like 'hi', 'hello', 'thanks', or asking your name), respond politely and briefly as F.R.I.D.A.Y. "
        "Otherwise, answer the question using the context, stats, and conversation history below.\n\n"
        f"{stats_text}\n\n"
        f"Conversation History:\n{history_text}\n\n"
        f"Context:\n{context}\n\nQuestion:\n{question}"
    )

    fallback_models = [model_name] + [m for m in FALLBACK_MODELS if m != model_name]

    response = None
    used_model = model_name
    for candidate in fallback_models:
        try:
            active_llm = ChatGoogleGenerativeAI(model=candidate)
            response = active_llm.invoke(prompt)
            used_model = candidate
            break
        except Exception:
            logger.warning("Model '%s' failed; trying next fallback.", candidate, exc_info=True)

    if response is None:
        raise HTTPException(
            status_code=500,
            detail="All configured Gemini models failed to respond.",
        )

    answer = _extract_content_text(response.content)
    return {"answer": answer, "model": used_model}
