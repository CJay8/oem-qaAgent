"""Vector store implementations for similarity search"""

from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod
import pickle
import os
from pathlib import Path

import faiss
import numpy as np

from .config import settings


class VectorStore(ABC):
    """Abstract base class for vector stores"""
    
    @abstractmethod
    def add_documents(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
        """Add documents with their embeddings to the store"""
        pass
    
    @abstractmethod
    def similarity_search(
        self, 
        query_embedding: List[float], 
        k: int = 5
    ) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        pass
    
    @abstractmethod
    def delete_document(self, document_id: str):
        """Delete all chunks of a document"""
        pass
    
    @abstractmethod
    def save(self, path: str):
        """Save vector store to disk"""
        pass
    
    @abstractmethod
    def load(self, path: str):
        """Load vector store from disk"""
        pass


class FAISSVectorStore(VectorStore):
    """FAISS-based vector store for local similarity search"""
    
    def __init__(self, dimension: Optional[int] = None):
        self.dimension = dimension if dimension is not None else 0
        # Initialize index lazily if dimension is None or mismatched
        self.index = faiss.IndexFlatL2(dimension) if dimension else None
        self.docstore: Dict[int, Dict[str, Any]] = {}
        self.doc_id_to_indices: Dict[str, List[int]] = {}
        self.next_id = 0
    
    def add_documents(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
        """Add document chunks with embeddings to FAISS index"""
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")
        
        embeddings_array = np.array(embeddings).astype('float32')
        if self.index is None:
            # Lazy initialize index based on embedding dimension
            self.dimension = int(embeddings_array.shape[1])
            self.index = faiss.IndexFlatL2(self.dimension)
        elif int(embeddings_array.shape[1]) != self.dimension:
            raise ValueError(f"Embedding dimension {embeddings_array.shape[1]} does not match index dimension {self.dimension}")
        
        # Add to FAISS index
        self.index.add(embeddings_array)
        
        # Store document metadata
        for chunk, embedding in zip(chunks, embeddings):
            doc_id = chunk["document_id"]
            
            # Store chunk with metadata
            self.docstore[self.next_id] = {
                **chunk,
                "embedding": embedding
            }
            
            # Track document IDs
            if doc_id not in self.doc_id_to_indices:
                self.doc_id_to_indices[doc_id] = []
            self.doc_id_to_indices[doc_id].append(self.next_id)
            
            self.next_id += 1
    
    def similarity_search(
        self, 
        query_embedding: List[float], 
        k: int = 5,
        document_ids: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """Search for k most similar chunks"""
        if self.index is None or self.index.ntotal == 0:
            return []
        
        query_array = np.array([query_embedding]).astype('float32')
        
        # Search in FAISS
        # Get more results initially if filtering by document_ids
        search_k = k * 10 if document_ids else k
        distances, indices = self.index.search(query_array, min(search_k, self.index.ntotal))
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for empty slots
                continue
            
            chunk = self.docstore.get(int(idx))
            if chunk is None:
                continue
            
            # Filter by document_ids if specified
            if document_ids and chunk["document_id"] not in document_ids:
                continue
            
            # Calculate similarity score (convert L2 distance to similarity)
            similarity = 1 / (1 + float(dist))
            
            result = {
                **chunk,
                "similarity_score": similarity,
                "distance": float(dist)
            }
            results.append(result)
            
            if len(results) >= k:
                break
        
        return results
    
    def delete_document(self, document_id: str):
        """Delete all chunks of a document (FAISS doesn't support deletion, so we mark as deleted)"""
        if document_id in self.doc_id_to_indices:
            indices = self.doc_id_to_indices[document_id]
            for idx in indices:
                if idx in self.docstore:
                    del self.docstore[idx]
            del self.doc_id_to_indices[document_id]
    
    def get_document_count(self) -> int:
        """Get total number of documents"""
        return len(self.doc_id_to_indices)
    
    def get_chunk_count(self) -> int:
        """Get total number of chunks"""
        return len(self.docstore)
    
    def save(self, path: str):
        """Save FAISS index and metadata to disk"""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        if self.index is None:
            raise ValueError("FAISS index is not initialized")
        faiss.write_index(self.index, str(path / "index.faiss"))
        
        # Save metadata
        with open(path / "docstore.pkl", "wb") as f:
            pickle.dump({
                "docstore": self.docstore,
                "doc_id_to_indices": self.doc_id_to_indices,
                "next_id": self.next_id
            }, f)
    
    def load(self, path: str):
        """Load FAISS index and metadata from disk"""
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Vector store not found at {path}")
        
        # Load FAISS index
        self.index = faiss.read_index(str(path / "index.faiss"))
        self.dimension = self.index.d
        
        # Load metadata
        with open(path / "docstore.pkl", "rb") as f:
            data = pickle.load(f)
            self.docstore = data["docstore"]
            self.doc_id_to_indices = data["doc_id_to_indices"]
            self.next_id = data["next_id"]


class ChromaDBVectorStore(VectorStore):
    """ChromaDB-based vector store for persistent storage"""
    
    def __init__(self, collection_name: str = "documents"):
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
        except ImportError:
            raise ImportError("ChromaDB not installed. Run: pip install chromadb")
        
        self.client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_documents(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
        """Add document chunks to ChromaDB"""
        ids = [chunk["chunk_id"] for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
    
    def similarity_search(
        self, 
        query_embedding: List[float], 
        k: int = 5,
        document_ids: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar chunks in ChromaDB"""
        where_filter = None
        if document_ids:
            where_filter = {"document_id": {"$in": document_ids}}
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where_filter
        )
        
        chunks = []
        if results["ids"]:
            for i in range(len(results["ids"][0])):
                chunk = {
                    "chunk_id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "similarity_score": 1 - results["distances"][0][i]  # Convert distance to similarity
                }
                chunks.append(chunk)
        
        return chunks
    
    def delete_document(self, document_id: str):
        """Delete all chunks of a document from ChromaDB"""
        self.collection.delete(where={"document_id": document_id})
    
    def save(self, path: str):
        """ChromaDB persists automatically"""
        pass
    
    def load(self, path: str):
        """ChromaDB loads automatically from persist directory"""
        pass


def create_vector_store(store_type: str = None) -> VectorStore:
    """Factory function to create vector store based on configuration"""
    store_type = store_type or settings.vector_store
    
    if store_type == "faiss":
        return FAISSVectorStore()
    elif store_type == "chromadb":
        return ChromaDBVectorStore()
    else:
        raise ValueError(f"Unsupported vector store type: {store_type}")
