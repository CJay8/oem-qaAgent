"""Retriever module for finding relevant document chunks"""

from typing import List, Dict, Any, Optional
from .vector_store import VectorStore
from .embeddings import EmbeddingGenerator
from .config import settings


class Retriever:
    """Retrieves relevant document chunks based on queries"""
    
    def __init__(
        self, 
        vector_store: VectorStore,
        embedding_generator: EmbeddingGenerator
    ):
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        self.top_k = settings.top_k
        self.similarity_threshold = settings.similarity_threshold
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        document_ids: Optional[List[str]] = None,
        min_similarity: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks for a query
        
        Args:
            query: User's question
            top_k: Number of chunks to retrieve
            document_ids: Filter by specific documents
            min_similarity: Minimum similarity threshold
            
        Returns:
            List of relevant chunks with similarity scores
        """
        top_k = top_k or self.top_k
        min_similarity = min_similarity or self.similarity_threshold
        
        # Generate query embedding
        query_embedding = self.embedding_generator.generate_embedding(query)
        
        # Search vector store
        results = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            k=top_k * 2,  # Get more results for filtering
            document_ids=document_ids
        )
        
        # Filter by similarity threshold
        filtered_results = [
            result for result in results 
            if result.get("similarity_score", 0) >= min_similarity
        ]
        
        # Limit to top_k
        return filtered_results[:top_k]
    
    def retrieve_with_reranking(
        self,
        query: str,
        top_k: Optional[int] = None,
        document_ids: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve and rerank results for better relevance
        
        Args:
            query: User's question
            top_k: Number of chunks to retrieve
            document_ids: Filter by specific documents
            
        Returns:
            Reranked list of relevant chunks
        """
        # Initial retrieval
        results = self.retrieve(
            query=query,
            top_k=top_k,
            document_ids=document_ids
        )
        
        # Simple reranking based on query term matching
        query_terms = set(query.lower().split())
        
        for result in results:
            text = result.get("text", "").lower()
            
            # Count query term matches
            matches = sum(1 for term in query_terms if term in text)
            term_coverage = matches / len(query_terms) if query_terms else 0
            
            # Combine with similarity score
            result["rerank_score"] = (
                result.get("similarity_score", 0) * 0.7 +
                term_coverage * 0.3
            )
        
        # Sort by rerank score
        results.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        
        return results
    
    def get_context_for_generation(
        self,
        query: str,
        top_k: Optional[int] = None,
        document_ids: Optional[List[str]] = None,
        include_metadata: bool = True
    ) -> str:
        """
        Get formatted context string for LLM generation
        
        Args:
            query: User's question
            top_k: Number of chunks to retrieve
            document_ids: Filter by specific documents
            include_metadata: Include source metadata
            
        Returns:
            Formatted context string
        """
        results = self.retrieve_with_reranking(
            query=query,
            top_k=top_k,
            document_ids=document_ids
        )
        
        if not results:
            return "No relevant information found in the documents."
        
        context_parts = []
        for idx, result in enumerate(results, 1):
            text = result.get("text", "")
            
            if include_metadata:
                metadata = result.get("metadata", {})
                source = f"[Source {idx}: {metadata.get('filename', 'Unknown')}"
                
                if "page" in metadata:
                    source += f", Page {metadata['page']}"
                
                source += f"] (Relevance: {result.get('similarity_score', 0):.2f})"
                context_parts.append(f"{source}\n{text}")
            else:
                context_parts.append(text)
        
        return "\n\n---\n\n".join(context_parts)
