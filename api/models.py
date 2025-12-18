"""Pydantic models for API requests and responses"""

from pydantic import BaseModel, Field
from typing import List, Optional


class QueryRequest(BaseModel):
    """Request model for document query"""
    question: str = Field(..., description="Question to ask about the documents")
    document_ids: Optional[List[str]] = Field(None, description="Filter by specific document IDs")
    top_k: Optional[int] = Field(5, description="Number of chunks to retrieve", ge=1, le=20)
    include_sources: bool = Field(True, description="Include source citations in response")
    
    class Config:
        json_schema_extra = {
            "example": {
                "question": "What are the main findings?",
                "document_ids": ["doc_123456"],
                "top_k": 5,
                "include_sources": True
            }
        }


class SourceInfo(BaseModel):
    """Source citation information"""
    document_id: str
    chunk_id: str
    text: str
    similarity_score: float
    filename: str
    page: Optional[int] = None
    chunk_index: Optional[int] = None


class QueryResponse(BaseModel):
    """Response model for document query"""
    answer: str = Field(..., description="AI-generated answer")
    confidence: float = Field(..., description="Confidence score (0-1)", ge=0, le=1)
    sources: List[SourceInfo] = Field(default_factory=list, description="Source citations")
    processing_time: float = Field(..., description="Processing time in seconds")
    tokens_used: int = Field(0, description="Number of tokens used")
    model: str = Field(..., description="LLM model used")
    
    class Config:
        json_schema_extra = {
            "example": {
                "answer": "The main findings indicate...",
                "confidence": 0.92,
                "sources": [
                    {
                        "document_id": "doc_123456",
                        "chunk_id": "doc_123456_chunk_5",
                        "text": "According to our analysis...",
                        "similarity_score": 0.95,
                        "filename": "report.pdf",
                        "page": 5,
                        "chunk_index": 5
                    }
                ],
                "processing_time": 1.23,
                "tokens_used": 450,
                "model": "gpt-4"
            }
        }


class DocumentResponse(BaseModel):
    """Response model for document upload"""
    document_id: str = Field(..., description="Unique document identifier")
    filename: str = Field(..., description="Original filename")
    status: str = Field(..., description="Processing status")
    chunks: int = Field(..., description="Number of chunks created")
    processing_time: float = Field(..., description="Processing time in seconds")
    timestamp: str = Field(..., description="Processing timestamp")
    
    class Config:
        json_schema_extra = {
            "example": {
                "document_id": "doc_abc123def456",
                "filename": "report.pdf",
                "status": "success",
                "chunks": 45,
                "processing_time": 2.34,
                "timestamp": "2025-12-19T10:30:00"
            }
        }


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    version: str
    model: str
    vector_store: str
