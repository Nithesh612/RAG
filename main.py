
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

# Step 1: Embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# Step 2: Connect ChromaDB
vectorstore = Chroma(
    collection_name="rag_documents",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# Step 3: Create Retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)

import os

# Step 4: Model list (override default via GEMINI_MODEL in .env if desired)
default_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MODELS = [default_model] + [
    m
    for m in ["gemini-3.5-flash-lite", "gemini-4-carbon", "gemini-4-neon", "gemini-4-hydrogen"]
    if m != default_model
]

# Step 5: Ask Question
question = input("Enter your question: ")

# Step 6: Retrieve documents
docs = retriever.invoke(question)

context = "\n".join(
    doc.page_content for doc in docs
)

total_chars = len(context)
total_letters = sum(1 for c in context if c.isalpha())
total_words = len(context.split())
total_lines = len([ln for ln in context.splitlines() if ln.strip()])

# Step 7: Generate Answer with automatic model fallback
prompt = f"""
You are F.R.I.D.A.Y, an AI assistant.
If the user is just greeting or chatting (like 'hi', 'hello', 'thanks'), respond politely and briefly as F.R.I.D.A.Y.
Otherwise, answer the question using the context and stats below.

Retrieved Context Stats: {total_chars} characters, {total_letters} letters, {total_words} words, {total_lines} non-empty lines.

Context:
{context}

Question:
{question}
"""

response = None
used_model = default_model
last_error = None
for candidate in MODELS:
    try:
        llm = ChatGoogleGenerativeAI(model=candidate)
        response = llm.invoke(prompt)
        used_model = candidate
        break
    except Exception as exc:
        last_error = exc

if response is None:
    raise RuntimeError(f"All models failed: {last_error}")

answer = (
    "".join(block.get("text", "") for block in response.content if isinstance(block, dict))
    if isinstance(response.content, list)
    else response.content
)

print(f"\nModel: {used_model}")
print("Question:", question)
print("Answer:", answer)
