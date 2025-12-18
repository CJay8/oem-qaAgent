"""FastAPI application for Document Intelligence Q&A Agent"""

from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import List, Optional
import tempfile
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.rag_pipeline import RAGPipeline
from src.config import settings
from .models import QueryRequest, QueryResponse, DocumentResponse, HealthResponse

# Initialize FastAPI app
app = FastAPI(
    title="Document Intelligence Q&A API",
    description="REST API for document-based question answering using RAG",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG pipeline
pipeline = RAGPipeline()


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    print("🚀 Document Intelligence Q&A API started")
    print(f"📊 Using model: {settings.model_name}")
    print(f"🔍 Vector store: {settings.vector_store}")


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint"""
    return {
        "message": "Document Intelligence Q&A API",
        "version": "0.1.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "version": "0.1.0",
        "model": settings.model_name,
        "vector_store": settings.vector_store
    }


@app.post("/upload", response_model=DocumentResponse, tags=["Documents"])
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and process a document
    
    Supported formats: PDF, DOCX, TXT, MD
    """
    # Validate file extension
    file_extension = Path(file.filename).suffix.lower()[1:]
    if file_extension not in settings.get_allowed_extensions():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type. Allowed: {settings.allowed_extensions}"
        )
    
    # Save to temporary file
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_extension}") as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_path = tmp_file.name
        
        # Check file size
        file_size = Path(tmp_path).stat().st_size
        if file_size > settings.max_upload_size:
            Path(tmp_path).unlink()
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File too large. Maximum size: {settings.max_upload_size / 1024 / 1024:.1f}MB"
            )
        
        # Process document
        result = pipeline.add_document(tmp_path)
        
        # Clean up
        Path(tmp_path).unlink(missing_ok=True)
        
        return DocumentResponse(**result)
    
    except Exception as e:
        # Clean up on error
        if 'tmp_path' in locals():
            Path(tmp_path).unlink(missing_ok=True)
        
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing document: {str(e)}"
        )


@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query_documents(request: QueryRequest):
    """
    Query processed documents with a question
    
    Returns an AI-generated answer based on document content
    """
    if not request.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty"
        )
    
    try:
        result = pipeline.query(
            question=request.question,
            document_ids=request.document_ids,
            top_k=request.top_k,
            include_sources=request.include_sources
        )
        
        return QueryResponse(**result)
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}"
        )


@app.get("/documents", tags=["Documents"])
async def list_documents():
    """List all processed documents"""
    try:
        documents = pipeline.list_documents()
        return {"documents": documents, "count": len(documents)}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error listing documents: {str(e)}"
        )


@app.get("/documents/{document_id}", tags=["Documents"])
async def get_document(document_id: str):
    """Get information about a specific document"""
    doc_info = pipeline.get_document_info(document_id)
    
    if doc_info is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found"
        )
    
    return doc_info


@app.delete("/documents/{document_id}", tags=["Documents"])
async def delete_document(document_id: str):
    """Delete a document from the system"""
    try:
        result = pipeline.delete_document(document_id)
        
        if result['status'] == 'error':
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=result['message']
            )
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error deleting document: {str(e)}"
        )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": f"Internal server error: {str(exc)}"}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True
    )
