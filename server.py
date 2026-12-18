import base64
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

app = FastAPI(title="F.R.I.D.A.Y RAG Assistant")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vectorstore = Chroma(
    collection_name="rag_documents",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
def _find_ui_file(filename: str) -> str:
    for folder in ("streamlit", "Streamlit"):
        candidate = os.path.join(BASE_DIR, folder, filename)
        if os.path.exists(candidate):
            return candidate
    return os.path.join(BASE_DIR, "streamlit", filename)


HTML_PATH = _find_ui_file("index.html")
ICON_PATH = _find_ui_file("friday_icon.jpg")


class AskRequest(BaseModel):
    question: str
    mode: str = "auto"
    model: str = "gemini-3.5-flash-lite"
    history: list[dict] = []


class UploadRequest(BaseModel):
    filename: str
    content_base64: str


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    path = _find_ui_file("index.html")
    if not os.path.exists(path):
        raise HTTPException(
            status_code=500,
            detail=f"UI file not found at {path}. Base dir contents: {os.listdir(BASE_DIR)}",
        )
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/friday_icon.jpg")
def serve_icon():
    if os.path.exists(ICON_PATH):
        return FileResponse(ICON_PATH)
    raise HTTPException(status_code=404, detail="Icon not found")


@app.post("/upload")
def upload_file(body: UploadRequest):
    filename = os.path.basename(body.filename or "uploaded.pdf")
    save_dir = os.path.join(BASE_DIR, "data", "documents")
    os.makedirs(save_dir, exist_ok=True)
    file_path = os.path.join(save_dir, filename)

    with open(file_path, "wb") as f:
        f.write(base64.b64decode(body.content_base64))

    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(file_path)
        docs = [
            Document(
                page_content=page.extract_text() or "",
                metadata={"source": file_path, "page": i},
            )
            for i, page in enumerate(reader.pages)
        ]
    elif ext == ".docx":
        import docx2txt
        text = docx2txt.process(file_path)
        docs = [Document(page_content=text, metadata={"source": file_path})]
    elif ext in (".xlsx", ".xls"):
        sheets = pd.read_excel(file_path, sheet_name=None)
        docs = [
            Document(
                page_content=f"Sheet: {sheet_name}\n" + df.to_string(index=False),
                metadata={"source": file_path, "sheet": sheet_name},
            )
            for sheet_name, df in sheets.items()
        ]
    elif ext == ".csv":
        df = pd.read_csv(file_path)
        docs = [Document(page_content=df.to_string(index=False), metadata={"source": file_path})]
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported file: {ext}")

    vectorstore.add_documents(docs)
    return {"message": f"Uploaded & indexed {filename} ({len(docs)} pages/chunks)."}


@app.post("/ask")
def ask(body: AskRequest):
    question = body.question.strip()
    mode = body.mode
    model_name = body.model
    history = body.history

    k_val = 4 if mode == "research" else 2
    retriever = vectorstore.as_retriever(search_kwargs={"k": k_val})
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)

    total_chars = len(context)
    total_letters = sum(1 for c in context if c.isalpha())
    total_words = len(context.split())
    total_lines = len([ln for ln in context.splitlines() if ln.strip()])
    stats_text = (
        f"Retrieved Context Stats: {total_chars} characters, "
        f"{total_letters} letters, {total_words} words, {total_lines} non-empty lines."
    )

    history_text = "\n".join(
        f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}"
        for m in history[-6:]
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

    fallback_models = [model_name] + [
        m
        for m in [
            "gemini-3.5-flash-lite",
            "gemini-4-carbon",
            "gemini-4-neon",
            "gemini-4-hydrogen",
        ]
        if m != model_name
    ]

    response = None
    used_model = model_name
    last_error = None
    for candidate in fallback_models:
        try:
            active_llm = ChatGoogleGenerativeAI(model=candidate)
            response = active_llm.invoke(prompt)
            used_model = candidate
            break
        except Exception as exc:
            last_error = exc

    if response is None:
        raise HTTPException(status_code=500, detail=f"All models failed: {last_error}")

    answer = (
        "".join(b.get("text", "") for b in response.content if isinstance(b, dict))
        if isinstance(response.content, list)
        else response.content
    )

    return {"answer": answer, "model": used_model}
