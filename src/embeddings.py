"""Embedding generation module with OpenAI or Local Mode (hash/SBERT)"""

from typing import List, Optional
import asyncio
import numpy as np
try:
    from openai import OpenAI, AsyncOpenAI  # type: ignore
except Exception:
    OpenAI = None  # type: ignore
    AsyncOpenAI = None  # type: ignore

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception:
    SentenceTransformer = None  # type: ignore

from .config import settings


class EmbeddingGenerator:
    """Generates vector embeddings (OpenAI or Local Mode)"""
    
    def __init__(self, api_key: Optional[str] = None, use_local: Optional[bool] = None):
        self.use_local = settings.use_local_mode if use_local is None else use_local
        self.local_backend = "sbert" if SentenceTransformer is not None else "hash"
        self._st_model = None
        if self.use_local:
            self.api_key = None
            if self.local_backend == "sbert":
                # Prefer compact, widely available model
                model_name = getattr(settings, "local_embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
                self._st_model = SentenceTransformer(model_name) if SentenceTransformer else None
                self.model = model_name
                self.client = None
                self.async_client = None
                self.dimension = int(self._st_model.get_sentence_embedding_dimension()) if self._st_model else 2048
            else:
                self.model = "local-hash-embedding"
                self.client = None
                self.async_client = None
                self.dimension = 2048  # fixed-size local hashing vector
        else:
            self.api_key = api_key or settings.openai_api_key
            self.model = settings.embedding_model
            if OpenAI is None:
                raise RuntimeError("OpenAI client not available; set USE_LOCAL_MODE=true or install openai")
            self.client = OpenAI(api_key=self.api_key)
            self.async_client = AsyncOpenAI(api_key=self.api_key)
            self.dimension = 1536  # ada-002 embedding dimension
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text
        
        Args:
            text: Text to embed
            
        Returns:
            List of floats representing the embedding vector
        """
        # Clean and truncate text if needed
        text = text.replace("\n", " ").strip()
        
        if not text:
            return [0.0] * self.dimension
        
        if self.use_local:
            if self.local_backend == "sbert" and self._st_model is not None:
                emb = self._st_model.encode([text], normalize_embeddings=True)
                return emb[0].astype('float32').tolist()
            return self._hash_embedding(text)
        else:
            response = self.client.embeddings.create(
                input=[text],
                model=self.model
            )
            return response.data[0].embedding
    
    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batch
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        if not texts:
            return []
        
        # Clean texts
        cleaned_texts = [text.replace("\n", " ").strip() for text in texts]
        cleaned_texts = [text if text else " " for text in cleaned_texts]
        
        if self.use_local:
            if self.local_backend == "sbert" and self._st_model is not None:
                embs = self._st_model.encode(cleaned_texts, normalize_embeddings=True)
                return [e.astype('float32').tolist() for e in np.array(embs)]
            return [self._hash_embedding(t) for t in cleaned_texts]
        else:
            batch_size = 2048
            all_embeddings = []
            for i in range(0, len(cleaned_texts), batch_size):
                batch = cleaned_texts[i:i + batch_size]
                response = self.client.embeddings.create(
                    input=batch,
                    model=self.model
                )
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)
            return all_embeddings
    
    async def generate_embeddings_async(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings asynchronously for better performance
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        if self.use_local:
            return self.generate_embeddings_batch(texts)
        else:
            if not texts:
                return []
            cleaned_texts = [text.replace("\n", " ").strip() for text in texts]
            cleaned_texts = [text if text else " " for text in cleaned_texts]
            batch_size = 2048
            tasks = []
            for i in range(0, len(cleaned_texts), batch_size):
                batch = cleaned_texts[i:i + batch_size]
                task = self._generate_batch_async(batch)
                tasks.append(task)
            results = await asyncio.gather(*tasks)
            all_embeddings = []
            for batch_embeddings in results:
                all_embeddings.extend(batch_embeddings)
            return all_embeddings
    
    async def _generate_batch_async(self, texts: List[str]) -> List[List[float]]:
        """Helper method for async batch generation"""
        if self.use_local:
            if self.local_backend == "sbert" and self._st_model is not None:
                embs = self._st_model.encode(texts, normalize_embeddings=True)
                return [e.astype('float32').tolist() for e in np.array(embs)]
            return [self._hash_embedding(t) for t in texts]
        else:
            response = await self.async_client.embeddings.create(
                input=texts,
                model=self.model
            )
            return [item.embedding for item in response.data]
    
    def cosine_similarity(
        self, 
        embedding1: List[float], 
        embedding2: List[float]
    ) -> float:
        """
        Calculate cosine similarity between two embeddings
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Similarity score between -1 and 1
        """
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))

    def _hash_embedding(self, text: str) -> List[float]:
        """Simple local embedding based on hashed token counts (bag-of-words)."""
        import hashlib
        dim = self.dimension
        vec = np.zeros(dim, dtype=np.float32)
        for token in text.lower().split():
            h = int(hashlib.md5(token.encode()).hexdigest(), 16)
            idx = h % dim
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.astype('float32').tolist()
