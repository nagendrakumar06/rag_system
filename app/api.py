"""
FastAPI backend for the RAG chat application.
Provides REST API endpoints for document upload and chat functionality.
"""
import os

# Force CPU-only mode for PyTorch (must be set before importing PyTorch)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TORCH_USE_CUDA_DSA"] = "0"

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uuid
from pathlib import Path

from app.document_processor import DocumentProcessor
from app.distributed_vector_store import DistributedVectorStore
from app.rag_engine import RAGEngine
from config import settings


# Initialize FastAPI app
app = FastAPI(
    title="RAG Chat API",
    description="API for chatting with your documents using RAG",
    version="1.0.0"
)

# Enable CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
vector_store = DistributedVectorStore(
    hdfs_local_mode=True,
    faiss_index_path=settings.faiss_index_path,
    mapping_csv_path=settings.mapping_csv_path,
    embedding_model_name=settings.embedding_model,
    embedding_dim=settings.embedding_dim
)

rag_engine = RAGEngine(
    vector_store=vector_store,
    ollama_base_url=settings.ollama_base_url,
    ollama_model=settings.ollama_model
)

document_processor = DocumentProcessor(
    chunk_size=settings.chunk_size,
    chunk_overlap=settings.chunk_overlap
)

# Create uploads directory
UPLOAD_DIR = Path("./uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


# Request/Response models
class ChatRequest(BaseModel):
    """Request model for chat queries."""
    question: str
    top_k: Optional[int] = None
    similarity_threshold: Optional[float] = None


class ChatResponse(BaseModel):
    """Response model for chat queries."""
    answer: str
    sources: List[dict]
    context_used: bool
    metadata: dict


class UploadResponse(BaseModel):
    """Response model for document uploads."""
    document_id: str
    filename: str
    chunks_created: int
    message: str


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    ollama_available: bool
    vector_store_stats: dict


@app.get("/", tags=["General"])
async def root():
    """Root endpoint."""
    return {
        "message": "RAG Chat API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "upload": "/upload",
            "chat": "/chat",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """
    Health check endpoint.
    Verifies that Ollama is accessible and vector store is working.
    """
    import ollama
    
    # Check Ollama availability
    ollama_available = False
    try:
        models = ollama.list()
        ollama_available = True
    except Exception:
        pass
    
    # Get vector store stats
    stats = vector_store.get_collection_stats()
    
    return {
        "status": "healthy" if ollama_available else "degraded",
        "ollama_available": ollama_available,
        "vector_store_stats": stats
    }


@app.post("/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and process a document.
    
    Supported formats: PDF, DOCX, TXT, MD
    
    The document will be:
    1. Extracted (text extraction)
    2. Chunked (split into manageable pieces)
    3. Embedded (converted to vectors)
    4. Stored in the vector database
    """
    # Validate file type
    allowed_extensions = {'.pdf', '.docx', '.doc', '.txt', '.md'}
    file_ext = Path(file.filename).suffix.lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_ext}. "
                   f"Supported types: {', '.join(allowed_extensions)}"
        )
    
    # Generate unique document ID
    document_id = str(uuid.uuid4())
    
    # Save uploaded file temporarily
    file_path = UPLOAD_DIR / f"{document_id}{file_ext}"
    
    try:
        # Save file
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Process document
        print(f"Processing document: {file.filename}")
        
        # Extract text
        text = document_processor.extract_text(str(file_path))
        
        if not text or len(text.strip()) < 50:
            raise HTTPException(
                status_code=400,
                detail="Document appears to be empty or too short"
            )
        
        # Chunk text
        chunks = document_processor.chunk_text(
            text,
            metadata={
                "filename": file.filename,
                "file_type": file_ext
            }
        )
        
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="Failed to create chunks from document"
            )
        
        # Add to vector store
        vector_store.add_documents(chunks, document_id, file.filename)
        
        # Clean up temporary file
        file_path.unlink()
        
        return {
            "document_id": document_id,
            "filename": file.filename,
            "chunks_created": len(chunks),
            "message": f"Document processed successfully. Created {len(chunks)} chunks."
        }
        
    except HTTPException:
        # Re-raise HTTP exceptions
        if file_path.exists():
            file_path.unlink()
        raise
    except Exception as e:
        # Clean up on error
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(
            status_code=500,
            detail=f"Error processing document: {str(e)}"
        )


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest):
    """
    Ask a question and get an answer based on the uploaded documents.
    
    The RAG pipeline will:
    1. Search for relevant document chunks
    2. Retrieve top-k most similar chunks
    3. Generate answer using LLM with retrieved context
    4. Return answer with source citations
    """
    if not request.question or not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )
    
    try:
        # Query the RAG engine
        result = rag_engine.query(
            question=request.question,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold
        )
        
        return result
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )


@app.get("/stats", tags=["General"])
async def get_stats():
    """Get statistics about the vector store."""
    return vector_store.get_collection_stats()


@app.delete("/documents/{document_id}", tags=["Documents"])
async def delete_document(document_id: str):
    """Delete a document and all its chunks from the vector store."""
    try:
        vector_store.delete_document(document_id)
        return {"message": f"Document {document_id} deleted successfully"}
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error deleting document: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True
    )
