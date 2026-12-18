import base64
import json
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

st.set_page_config(page_title="F.R.I.D.A.Y", page_icon="Streamlit/friday_icon.jpg", layout="wide")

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


@st.cache_resource(show_spinner=False)
def start_rag_server():
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma(
        collection_name="rag_documents",
        embedding_function=embeddings,
        persist_directory="./chroma_db",
    )
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

    class RAGHandler(BaseHTTPRequestHandler):
        def _send_cors(self, code=200):
            self.send_response(code)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Type", "application/json")
            self.end_headers()

        def do_OPTIONS(self):
            self._send_cors(204)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))

            if self.path == "/upload":
                filename = os.path.basename(body.get("filename", "uploaded.pdf"))
                content_b64 = body.get("content_base64", "")
                save_dir = os.path.join("data", "documents")
                os.makedirs(save_dir, exist_ok=True)
                file_path = os.path.join(save_dir, filename)
                with open(file_path, "wb") as f:
                    f.write(base64.b64decode(content_b64))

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
                    docs = [
                        Document(
                            page_content=df.to_string(index=False),
                            metadata={"source": file_path},
                        )
                    ]
                else:
                    self._send_cors(400)
                    self.wfile.write(json.dumps({"error": f"Unsupported file: {ext}"}).encode("utf-8"))
                    return

                vectorstore.add_documents(docs)
                self._send_cors(200)
                self.wfile.write(json.dumps({"message": f"Uploaded & indexed {filename} ({len(docs)} pages/chunks)."}).encode("utf-8"))
                return

            if self.path != "/ask":
                self._send_cors(404)
                self.wfile.write(json.dumps({"error": "Not found"}).encode())
                return

            question = body.get("question", "").strip()
            mode = body.get("mode", "auto")
            model_name = body.get("model", "gemini-3.5-flash-lite")
            history = body.get("history", [])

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
                self._send_cors(500)
                self.wfile.write(json.dumps({"answer": f"All models failed: {last_error}"}).encode("utf-8"))
                return

            answer = (
                "".join(b.get("text", "") for b in response.content if isinstance(b, dict))
                if isinstance(response.content, list)
                else response.content
            )

            self._send_cors(200)
            self.wfile.write(json.dumps({"answer": answer, "model": used_model}).encode("utf-8"))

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

html_path = os.path.join(os.path.dirname(__file__), "index.html")
with open(html_path, "r", encoding="utf-8") as f:
    html_content = f.read().replace("http://127.0.0.1:8502", f"http://127.0.0.1:{server_port}")

st.iframe(html_content, height=750)
