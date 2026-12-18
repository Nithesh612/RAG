import base64
import binascii
import importlib.util
import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pypdf import PdfReader

load_dotenv()

logger = logging.getLogger("friday_rag_ui")
logging.basicConfig(level=logging.INFO)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CURRENT_DIR)
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "documents")
ICON_PATH = os.path.join(CURRENT_DIR, "friday_icon.jpg")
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

st.set_page_config(page_title="F.R.I.D.A.Y", page_icon=ICON_PATH, layout="wide")

# Remove Streamlit default padding and header so index.html fills the screen
st.markdown(
    """
    <style>
    html, body, .stApp {
        background-color: #09090b !important;
        margin: 0 !important;
        padding: 0 !important;
        overflow: hidden !important;
    }
    header[data-testid="stHeader"],
    div[data-testid="stToolbar"],
    div[data-testid="stDecoration"] {
        display: none !important;
    }
    .block-container {
        padding: 0 !important;
        margin: 0 !important;
        max-width: 100% !important;
    }
    iframe {
        position: fixed !important;
        inset: 0 !important;
        width: 100vw !important;
        height: 100vh !important;
        border: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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


@st.cache_resource(show_spinner=False)
def start_rag_server():
    vectorstore_holder = {"instance": None}

    def get_vectorstore():
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        if not api_key:
            logger.error("GOOGLE_API_KEY is missing or empty.")
            raise RuntimeError("GOOGLE_API_KEY is not set.")
        if vectorstore_holder["instance"] is None:
            embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
            vectorstore_holder["instance"] = Chroma(
                collection_name="rag_documents",
                embedding_function=embeddings,
                persist_directory=CHROMA_DIR,
            )
        return vectorstore_holder["instance"]

    class RAGHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict):
            self.send_response(code)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode("utf-8"))

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_POST(self):
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except (TypeError, ValueError):
                self._send_json(400, {"detail": "Invalid Content-Length header."})
                return

            if content_length <= 0:
                self._send_json(400, {"detail": "Request body is empty."})
                return

            try:
                raw_body = self.rfile.read(content_length)
                body = json.loads(raw_body.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object.")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                self._send_json(400, {"detail": "Invalid JSON request body."})
                return

            try:
                if self.path == "/upload":
                    self._handle_upload(body)
                elif self.path == "/ask":
                    self._handle_ask(body)
                else:
                    self._send_json(404, {"detail": "Not found"})
            except Exception:
                logger.exception("Unhandled error while handling %s", self.path)
                self._send_json(500, {"detail": "Internal server error."})

        def _handle_upload(self, body: dict):
            raw_name = str(body.get("filename") or "").replace("\\", "/").strip()
            filename = os.path.basename(raw_name) or "uploaded.pdf"
            ext = os.path.splitext(filename)[1].lower()
            if ext not in ALLOWED_EXTENSIONS:
                allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
                self._send_json(
                    400,
                    {"detail": f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed}."},
                )
                return

            b64_payload = str(body.get("content_base64") or "").strip()
            if not b64_payload:
                self._send_json(400, {"detail": "Empty file payload."})
                return
            if "," in b64_payload and b64_payload.startswith("data:"):
                b64_payload = b64_payload.split(",", 1)[1]

            if len(b64_payload) > int(MAX_UPLOAD_BYTES * 4 / 3) + 4:
                self._send_json(413, {"detail": "File exceeds the 20 MB upload limit."})
                return

            try:
                file_bytes = base64.b64decode(b64_payload, validate=True)
            except (binascii.Error, ValueError):
                self._send_json(400, {"detail": "Invalid base64 file content."})
                return

            if not file_bytes:
                self._send_json(400, {"detail": "Uploaded file is empty."})
                return
            if len(file_bytes) > MAX_UPLOAD_BYTES:
                self._send_json(413, {"detail": "File exceeds the 20 MB upload limit."})
                return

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
                        [
                            Document(
                                page_content=df.to_string(index=False).strip(),
                                metadata={"source": filename},
                            )
                        ]
                        if not df.empty
                        else []
                    )

                docs = [doc for doc in docs if doc.page_content and doc.page_content.strip()]
                if not docs:
                    os.remove(file_path)
                    self._send_json(
                        400,
                        {"detail": f"No readable text content found in '{filename}'."},
                    )
                    return

                vectorstore = get_vectorstore()
                vectorstore.add_documents(docs)
            except RuntimeError:
                if os.path.exists(file_path):
                    os.remove(file_path)
                self._send_json(
                    500,
                    {"detail": "Server configuration error: GOOGLE_API_KEY is not set."},
                )
                return
            except Exception:
                logger.exception("Failed to upload or index '%s'", filename)
                if os.path.exists(file_path):
                    try:
                        os.remove(file_path)
                    except OSError:
                        pass
                self._send_json(
                    500,
                    {"detail": f"Failed to process or index '{filename}'."},
                )
                return

            self._send_json(
                200,
                {"message": f"Uploaded & indexed {filename} ({len(docs)} pages/chunks)."},
            )

        def _handle_ask(self, body: dict):
            question = str(body.get("question") or "").strip()
            if not question:
                self._send_json(400, {"detail": "Question cannot be empty."})
                return

            mode = str(body.get("mode") or "auto")
            model_name = str(body.get("model") or FALLBACK_MODELS[0]).strip()
            history = body.get("history") if isinstance(body.get("history"), list) else []

            try:
                vectorstore = get_vectorstore()
                k_val = 4 if mode == "research" else 2
                retriever = vectorstore.as_retriever(search_kwargs={"k": k_val})
                docs = retriever.invoke(question)
            except RuntimeError:
                self._send_json(
                    500,
                    {"detail": "Server configuration error: GOOGLE_API_KEY is not set."},
                )
                return
            except Exception:
                logger.exception("Retriever query failed")
                self._send_json(
                    500,
                    {"detail": "Failed to retrieve context from the knowledge base."},
                )
                return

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
                self._send_json(
                    500,
                    {"detail": "All configured Gemini models failed to respond."},
                )
                return

            answer = _extract_content_text(response.content)
            self._send_json(200, {"answer": answer, "model": used_model})

        def log_message(self, format, *args):
            pass

    class ReusableHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    try:
        server = ReusableHTTPServer(("127.0.0.1", 8502), RAGHandler)
    except OSError:
        server = ReusableHTTPServer(("127.0.0.1", 0), RAGHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


_, server_port = start_rag_server()

html_path = os.path.join(CURRENT_DIR, "index.html")
with open(html_path, "r", encoding="utf-8") as f:
    html_content = f.read().replace("__API_BASE__", f"http://127.0.0.1:{server_port}")

st.iframe(html_content, height=750)
