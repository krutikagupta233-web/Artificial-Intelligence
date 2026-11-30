from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import shutil
import os
import uuid
from datetime import datetime
import logging

from document_processor import DocumentProcessor
from rag_engine import RAGEngine

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="RAG with Gemini API", version="1.0.0")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
doc_processor = DocumentProcessor()
rag_engine = RAGEngine()

# Store session data
sessions = {}

class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = None

class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    session_id: str

class UploadResponse(BaseModel):
    message: str
    session_id: str
    documents_processed: int

@app.get("/")
async def root():
    return {"message": "RAG with API", "status": "running"}

@app.post("/upload", response_model=UploadResponse)
async def upload_files(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...)
):
    """Upload and process multiple files"""
    try:
        session_id = str(uuid.uuid4())
        all_documents = []
        
        # Create session directory
        session_dir = f"./uploads/{session_id}"
        os.makedirs(session_dir, exist_ok=True)
        
        # Process each file
        for file in files:
            if file.filename:
                # Validate file type
                file_extension = os.path.splitext(file.filename)[1].lower()
                if file_extension not in ['.pdf', '.docx', '.xlsx', '.xls']:
                    raise HTTPException(
                        status_code=400, 
                        detail=f"Unsupported file type: {file_extension}. Please upload PDF, DOCX, or Excel files."
                    )
                
                # Process document
                documents = doc_processor.process_uploaded_file(file)
                all_documents.extend(documents)
                
                # Save file (optional)
                file_path = os.path.join(session_dir, file.filename)
                with open(file_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)
        
        if not all_documents:
            raise HTTPException(status_code=400, detail="No text could be extracted from the uploaded files")
        
        # Create vector store for this session
        vectorstore_dir = f"./vectorstores/{session_id}"
        success = rag_engine.create_vectorstore(all_documents, vectorstore_dir)
        
        if not success:
            raise HTTPException(status_code=500, detail="Failed to create vector store")
        
        # Create QA chain
        rag_engine.create_qa_chain()
        
        # Store session info
        sessions[session_id] = {
            "id": session_id,
            "created_at": datetime.now(),
            "document_count": len(all_documents),
            "vectorstore_dir": vectorstore_dir
        }
        
        return UploadResponse(
            message=f"Successfully processed {len(files)} files",
            session_id=session_id,
            documents_processed=len(all_documents)
        )
        
    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Query the RAG system"""
    try:
        if not request.session_id:
            raise HTTPException(status_code=400, detail="No session ID provided. Please upload documents first.")
        
        if request.session_id not in sessions:
            # Try to load existing vector store
            vectorstore_dir = f"./vectorstores/{request.session_id}"
            if os.path.exists(vectorstore_dir):
                success = rag_engine.load_vectorstore(vectorstore_dir)
                if success:
                    rag_engine.create_qa_chain()
                    sessions[request.session_id] = {
                        "id": request.session_id,
                        "loaded_from_disk": True
                    }
                else:
                    raise HTTPException(status_code=404, detail="Session not found")
            else:
                raise HTTPException(status_code=404, detail="Session not found")
        
        # Process query
        result = rag_engine.query(request.question)
        
        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            session_id=request.session_id
        )
        
    except Exception as e:
        logger.error(f"Query error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sessions/{session_id}")
async def get_session_info(session_id: str):
    """Get information about a session"""
    if session_id in sessions:
        session_info = sessions[session_id]
        # Convert datetime to string for JSON serialization
        if "created_at" in session_info:
            session_info["created_at"] = session_info["created_at"].isoformat()
        return session_info
    else:
        raise HTTPException(status_code=404, detail="Session not found")

@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a session and its data"""
    try:
        # Remove from sessions dict
        if session_id in sessions:
            del sessions[session_id]
        
        # Delete vector store
        vectorstore_dir = f"./vectorstores/{session_id}"
        if os.path.exists(vectorstore_dir):
            shutil.rmtree(vectorstore_dir)
        
        # Delete uploaded files
        upload_dir = f"./uploads/{session_id}"
        if os.path.exists(upload_dir):
            shutil.rmtree(upload_dir)
        
        return {"message": f"Session {session_id} deleted successfully"}
        
    except Exception as e:
        logger.error(f"Delete error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Create necessary directories
    os.makedirs("./uploads", exist_ok=True)
    os.makedirs("./vectorstores", exist_ok=True)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)