import uuid
import io
import re
import os
from typing import List, Dict
from datetime import datetime
import logging
 
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
import PyPDF2
from openai import AzureOpenAI
from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential
from pymongo import MongoClient
from dotenv import load_dotenv
 
load_dotenv()
 
app = FastAPI(title="RAG Chatbot")
 
# Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
logger = logging.getLogger(__name__)
 
 
# ─────────────────────────────────────────────
# CLIENTS
# ─────────────────────────────────────────────
 
openai_client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_API_VERSION", "2025-01-01-preview"),
    azure_endpoint=os.getenv("AZURE_API_BASE"),
)
CHAT_MODEL = os.getenv("AZURE_CHAT_MODEL_DEPLOYMENT", "RG-LAW-GPT-CHAT-gpt-4o")
 
statutes_search = SearchClient(
    endpoint=os.getenv("AZURE_SEARCH_ENDPOINT_V3_STATUE"),
    index_name=os.getenv("AZURE_SEARCH_STATUTES_INDEX_NAME_V3", "legal-chat-statutes-index"),
    credential=AzureKeyCredential(os.getenv("AZURE_SEARCH_API_KEY_V3_STATUE")),
)
 
cases_search = SearchClient(
    endpoint=os.getenv("AZURE_SEARCH_ENDPOINT_V4_CASES"),
    index_name=os.getenv("AZURE_SEARCH_CASES_INDEX_NAME_V4", "legal-chat-vector"),
    credential=AzureKeyCredential(os.getenv("AZURE_SEARCH_API_KEY_V4_CASES")),
)
 
try:
    mongo = MongoClient(os.getenv("COSMOSDB_CONNECTION_STRING"), serverSelectionTimeoutMS=5000)
    history_col = mongo[os.getenv("CHAT_HISTORIES_DB_NAME", "chat_histories")][os.getenv("CHAT_HISTORIES_COLLECTION_NAME", "chat_history_collection_prod")]
except Exception as e:
    logger.warning("CosmosDB connection failed (non-fatal): %s", e)
    history_col = None
 
memory_chunks: List[Dict] = []
 
 
# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
 
def extract_text(file_bytes: bytes, filename: str) -> str:
    if filename.lower().endswith(".pdf"):
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return file_bytes.decode("utf-8", errors="ignore")
 
 
def chunk_text(text: str, size: int = 500, overlap: int = 50) -> List[str]:
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start:start + size]))
        start += size - overlap
    return chunks
 
 
def search_memory(query: str, top: int = 4) -> List[Dict]:
    if not memory_chunks:
        return []
    q_words = set(re.findall(r'\w+', query.lower()))
    scored = sorted(
        memory_chunks,
        key=lambda c: len(q_words & set(re.findall(r'\w+', c["text"].lower()))),
        reverse=True
    )
    return scored[:top]
 
 
def search_azure(client: SearchClient, query: str, top: int = 3) -> List[Dict]:
    try:
        results = client.search(search_text=query, top=top)
        chunks = []
        for r in results:
            text = r.get("content") or r.get("text") or r.get("chunk") or str(r)
            source = r.get("source") or r.get("title") or r.get("id") or "Azure"
            chunks.append({"text": str(text)[:1000], "source": source})
        return chunks
    except Exception as e:
        logger.exception("Azure search error for query '%s'", query)
        return []
 
 
def build_context(chunks: List[Dict]) -> str:
    if not chunks:
        return "No relevant context found."
    return "\n\n".join(f"[{i+1}] Source: {c['source']}\n{c['text']}" for i, c in enumerate(chunks))
 
 
def get_history(session_id: str) -> List[Dict]:
    if history_col is None:
        return []
    try:
        docs = list(history_col.find({"session_id": session_id}).sort("ts", 1).limit(10))
        return [{"role": d["role"], "content": d["content"]} for d in docs]
    except:
        return []
 
 
def save_message(session_id: str, role: str, content: str):
    if history_col is None:
        return
    try:
        history_col.insert_one({"session_id": session_id, "role": role, "content": content, "ts": datetime.utcnow()})
    except Exception as e:
        logger.exception("Failed to save message for session %s", session_id)
 
 
def ask_gpt(query: str, context: str, history: List[Dict]) -> str:
    system = f"""You are a helpful AI assistant. Use the context below to answer accurately.
If the context doesn't have enough info, say so but still try to help.
 
--- CONTEXT ---
{context}
--- END ---"""
 
    messages = [{"role": "system", "content": system}]
    messages += history[-6:]
    messages.append({"role": "user", "content": query})
 
    try:
        response = openai_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=1024,
        )
        return response.choices[0].message.content
    except Exception as e:
        logger.exception("OpenAI chat completion failed for query: %s", query)
        return "⚠️ The AI service is currently unavailable. Please try again later."
 
 
# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
 
@app.get("/")
async def index():
    return FileResponse("templates/index.html")
 
 
@app.post("/chat")
async def chat(message: str = Form(...), session_id: str = Form(...)):
    history = get_history(session_id)
    chunks = search_memory(message, top=4) + search_azure(statutes_search, message, top=3) + search_azure(cases_search, message, top=3)
    context = build_context(chunks)
    answer = ask_gpt(message, context, history)
    save_message(session_id, "user", message)
    save_message(session_id, "assistant", answer)
    return JSONResponse({"answer": answer})
 
 
@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    content = await file.read()
    text = extract_text(content, file.filename)
    chunks = chunk_text(text)
    for i, c in enumerate(chunks):
        memory_chunks.append({"text": c, "source": file.filename, "chunk_id": i})
    return JSONResponse({"message": f"✅ '{file.filename}' indexed into {len(chunks)} chunks."})
 
 
@app.delete("/upload/clear")
async def clear_uploads():
    memory_chunks.clear()
    return JSONResponse({"message": "Files cleared."})
 
 
@app.get("/session/new")
async def new_session():
    return JSONResponse({"session_id": str(uuid.uuid4())})
 
 
@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    if history_col is not None:
        try:
            history_col.delete_many({"session_id": session_id})
        except:
            pass
    return JSONResponse({"message": "Session cleared."})
 
 
@app.get("/health")
async def health():
    return JSONResponse({"status": "ok", "memory_chunks": len(memory_chunks)})
 