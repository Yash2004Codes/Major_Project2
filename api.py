from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import os
import argparse
from pydantic import BaseModel
from dotenv import load_dotenv

from main import load_config, init_components, build_qa_chain, ingest_pdf

load_dotenv()

app = FastAPI(title="OS Chatbot API")

# Global state to hold the RAG components
class RAGState:
    def __init__(self, use_local: bool = False):
        self.cfg = load_config()
        if use_local:
            self.cfg["use_local"] = True
            
        self.qdrant_store, self.embeddings, self.processor = init_components(self.cfg)
        self.qa_chain = None
        self._build_chain_if_ready()

    def _build_chain_if_ready(self):
        docs = self.qdrant_store.list_ingested_documents()
        if docs:
            self.qa_chain = build_qa_chain(self.cfg, self.qdrant_store, self.embeddings)

# Global state to hold the RAG components (initialized in main)
rag_state = None

def get_rag_state(use_local: bool = False):
    global rag_state
    if rag_state is None:
        print(f"🚀 Initializing RAG State (Local: {use_local})...")
        rag_state = RAGState(use_local=use_local)
    return rag_state

class QuestionRequest(BaseModel):
    question: str
    use_rag: bool = True

@app.post("/ask")
def ask_question(req: QuestionRequest):
    state = get_rag_state()
    if not state.qa_chain:
        raise HTTPException(status_code=400, detail="Knowledge base is empty. Upload a PDF first.")
    
    response = state.qa_chain.ask(req.question, use_rag=req.use_rag)
    
    # format sources
    sources = []
    contexts = []
    if response.get("source_documents"):
        from rag.qa_chain import terminalChain
        sources_text = terminalChain.format_source_references(response["source_documents"])
        # Split by newline and remove empty lines
        sources = [s.strip() for s in sources_text.split("\n") if s.strip()]
        contexts = [doc.page_content for doc in response["source_documents"]]
        
    return {
        "answer": response["answer"],
        "sources": sources,
        "contexts": contexts
    }

@app.get("/status")
async def get_status():
    state = get_rag_state()
    docs = state.qdrant_store.list_ingested_documents()
    model_type = "local_fine_tuned" if state.cfg.get("use_local") else "gemini"
    return {
        "status": "ok", 
        "documents": docs, 
        "chain_ready": state.qa_chain is not None,
        "model": model_type
    }

# Upload endpoint to save the file temporarily and ingest it
@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    file_path = f"temp_{file.filename}"
    with open(file_path, "wb") as f:
        f.write(file.file.read())
        
    try:
        state = get_rag_state()
        ok = ingest_pdf(file_path, state.cfg, state.qdrant_store, state.embeddings, state.processor)
        if ok:
            state._build_chain_if_ready()
            return {"message": f"Successfully ingested {file.filename}"}
        else:
            raise HTTPException(status_code=500, detail="Failed to ingest PDF. Check terminal logs for details.")
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OS Chatbot API")
    parser.add_argument("--local", action="store_true", help="Force use of local fine-tuned model")
    args = parser.parse_args()
    
    # Initialize state once with the correct settings
    get_rag_state(use_local=args.local)
        
    uvicorn.run(app, host="0.0.0.0", port=8000)
