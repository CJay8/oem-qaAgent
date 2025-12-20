"""RAG Pipeline - End-to-end orchestration of the Q&A system"""

from typing import Dict, Any, List, Optional
from pathlib import Path
import time

from .document_processor import DocumentProcessor, validate_file
from .embeddings import EmbeddingGenerator
from .vector_store import VectorStore, create_vector_store
from .retriever import Retriever
from .generator import Generator
from .config import settings


class RAGPipeline:
    """Complete RAG pipeline for document Q&A"""
    
    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        openai_api_key: Optional[str] = None,
        use_local: Optional[bool] = None
    ):
        """
        Initialize RAG pipeline components
        
        Args:
            vector_store: Optional pre-initialized vector store
            openai_api_key: Optional OpenAI API key
        """
        # Initialize components
        self.document_processor = DocumentProcessor()
        self.embedding_generator = EmbeddingGenerator(api_key=openai_api_key, use_local=use_local)
        self.vector_store = vector_store or create_vector_store()
        self.retriever = Retriever(
            vector_store=self.vector_store,
            embedding_generator=self.embedding_generator
        )
        self.generator = Generator(api_key=openai_api_key, use_local=use_local)
        
        # Track processed documents
        self.processed_documents: Dict[str, Dict[str, Any]] = {}
    
    def add_document(self, file_path: str) -> Dict[str, Any]:
        """
        Add a document to the system
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Document processing result with metadata
        """
        start_time = time.time()
        
        # Validate file
        if not validate_file(file_path):
            raise ValueError(f"Invalid file: {file_path}")
        
        # Process document
        processed_doc = self.document_processor.process_document(file_path)
        doc_id = processed_doc["document_id"]
        
        # Generate embeddings for chunks
        chunk_texts = [chunk["text"] for chunk in processed_doc["chunks"]]
        embeddings = self.embedding_generator.generate_embeddings_batch(chunk_texts)
        
        # Add to vector store
        self.vector_store.add_documents(
            chunks=processed_doc["chunks"],
            embeddings=embeddings
        )
        
        # Track document
        self.processed_documents[doc_id] = {
            "filename": processed_doc["filename"],
            "file_type": processed_doc["file_type"],
            "chunk_count": processed_doc["chunk_count"],
            "processed_at": processed_doc["processed_at"],
            "metadata": processed_doc["metadata"]
        }
        
        processing_time = time.time() - start_time
        
        return {
            "document_id": doc_id,
            "filename": processed_doc["filename"],
            "status": "success",
            "chunks": processed_doc["chunk_count"],
            "processing_time": round(processing_time, 2),
            "timestamp": processed_doc["processed_at"]
        }
    
    def query(
        self,
        question: str,
        document_ids: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        include_sources: bool = True,
        stream: bool = False
    ) -> Dict[str, Any]:
        """
        Query the document collection
        
        Args:
            question: User's question
            document_ids: Optional list of specific documents to search
            top_k: Number of chunks to retrieve
            include_sources: Include source citations
            stream: Stream the response
            
        Returns:
            Answer with metadata and sources
        """
        start_time = time.time()
        
        # Retrieve relevant chunks
        retrieved_chunks = self.retriever.retrieve_with_reranking(
            query=question,
            top_k=top_k,
            document_ids=document_ids
        )
        
        if not retrieved_chunks:
            return {
                "answer": "I couldn't find any relevant information in the documents to answer your question.",
                "confidence": 0.0,
                "sources": [],
                "processing_time": round(time.time() - start_time, 2),
                "tokens_used": 0,
                "model": settings.model_name
            }
        
        # Get formatted context
        context = self.retriever.get_context_for_generation(
            query=question,
            top_k=top_k,
            document_ids=document_ids,
            include_metadata=True
        )
        
        # Generate answer
        if stream:
            # Return generator for streaming
            return self.generator.generate_streaming_answer(
                query=question,
                context=context
            )
        else:
            generation_result = self.generator.generate_answer(
                query=question,
                context=context
            )
        
        processing_time = time.time() - start_time
        
        # Prepare sources
        sources = []
        if include_sources:
            sources = self._format_sources(retrieved_chunks)
        
        return {
            "answer": generation_result["answer"],
            "confidence": generation_result["confidence"],
            "sources": sources,
            "processing_time": round(processing_time, 2),
            "tokens_used": generation_result.get("tokens_used", 0),
            "model": generation_result.get("model", settings.model_name)
        }
    
    def delete_document(self, document_id: str) -> Dict[str, str]:
        """
        Delete a document from the system
        
        Args:
            document_id: ID of the document to delete
            
        Returns:
            Deletion status
        """
        if document_id not in self.processed_documents:
            return {
                "status": "error",
                "message": f"Document {document_id} not found"
            }
        
        # Remove from vector store
        self.vector_store.delete_document(document_id)
        
        # Remove from tracking
        filename = self.processed_documents[document_id]["filename"]
        del self.processed_documents[document_id]
        
        return {
            "status": "success",
            "message": f"Document {filename} deleted successfully"
        }
    
    def list_documents(self) -> List[Dict[str, Any]]:
        """
        List all processed documents
        
        Returns:
            List of document metadata
        """
        # If we have tracked documents, return them
        if self.processed_documents:
            return [
                {
                    "document_id": doc_id,
                    **metadata
                }
                for doc_id, metadata in self.processed_documents.items()
            ]
        # Otherwise, derive summary from vector store if possible
        docs = []
        try:
            # FAISS-backed: use internal docstore
            if hasattr(self.vector_store, "doc_id_to_indices") and hasattr(self.vector_store, "docstore"):
                for doc_id, indices in getattr(self.vector_store, "doc_id_to_indices").items():
                    filename = None
                    # Find first chunk for filename
                    for idx in indices:
                        chunk = getattr(self.vector_store, "docstore").get(int(idx))
                        if chunk and chunk.get("metadata") and chunk["metadata"].get("filename"):
                            filename = chunk["metadata"]["filename"]
                            break
                    docs.append({
                        "document_id": doc_id,
                        "filename": filename or "Unknown",
                        "file_type": "unknown",
                        "chunk_count": len(indices),
                        "processed_at": "unknown",
                        "metadata": {}
                    })
        except Exception:
            pass
        return docs
    
    def get_document_info(self, document_id: str) -> Optional[Dict[str, Any]]:
        """
        Get information about a specific document
        
        Args:
            document_id: ID of the document
            
        Returns:
            Document metadata or None if not found
        """
        if document_id not in self.processed_documents:
            return None
        
        return {
            "document_id": document_id,
            **self.processed_documents[document_id]
        }
    
    def save_index(self, path: str):
        """
        Save vector store index to disk
        
        Args:
            path: Path to save the index
        """
        self.vector_store.save(path)
    
    def load_index(self, path: str):
        """
        Load vector store index from disk
        
        Args:
            path: Path to load the index from
        """
        self.vector_store.load(path)
    
    def _format_sources(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Format source citations from retrieved chunks"""
        sources = []
        
        for chunk in chunks:
            metadata = chunk.get("metadata", {})
            
            source = {
                "document_id": chunk.get("document_id", "unknown"),
                "chunk_id": chunk.get("chunk_id", "unknown"),
                "text": chunk.get("text", "")[:200] + "...",  # Truncate for brevity
                "similarity_score": round(chunk.get("similarity_score", 0), 3),
                "filename": metadata.get("filename", "Unknown")
            }
            
            # Add page number if available
            if "page" in metadata:
                source["page"] = metadata["page"]
            
            # Add chunk index
            if "chunk_index" in metadata:
                source["chunk_index"] = metadata["chunk_index"]
            
            sources.append(source)
        
        return sources
