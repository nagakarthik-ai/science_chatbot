from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag_service import chat
import uuid
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(
    title="Hybrid RAG Chatbot API",
    description="PDF-based chatbot using Vector DB + Knowledge Graph",
    version="1.0.0"
)

#adding middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Later restrict to Lovable domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

#Request & Response Models
class ChatRequest(BaseModel):
    session_id: str | None = None
    question: str

class ChatResponse(BaseModel):
    session_id: str
    answer: str


#create endpoing
@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    session_id = request.session_id or str(uuid.uuid4())

    try:
        answer = chat(session_id, request.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return ChatResponse(
        session_id=session_id,
        answer=answer
    )
#health check
@app.get("/health")
def health():
    return {"status": "ok"}
