"""Configuration management for Document Intelligence Q&A Agent"""

import os
from typing import Literal
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # OpenAI Configuration
    openai_api_key: str = Field(..., env="OPENAI_API_KEY")
    model_name: str = Field("gpt-4", env="MODEL_NAME")
    embedding_model: str = Field("text-embedding-ada-002", env="EMBEDDING_MODEL")
    
    # Vector Store Configuration
    vector_store: Literal["faiss", "chromadb", "pinecone"] = Field("faiss", env="VECTOR_STORE")
    chroma_persist_dir: str = Field("./data/chroma", env="CHROMA_PERSIST_DIR")
    faiss_index_dir: str = Field("./data/faiss", env="FAISS_INDEX_DIR")
    autosave_index: bool = Field(True, env="AUTOSAVE_INDEX")
    pinecone_api_key: str = Field("", env="PINECONE_API_KEY")
    pinecone_environment: str = Field("us-west1-gcp", env="PINECONE_ENVIRONMENT")
    pinecone_index: str = Field("doc-qa", env="PINECONE_INDEX")
    
    # Document Processing
    chunk_size: int = Field(1000, env="CHUNK_SIZE")
    chunk_overlap: int = Field(200, env="CHUNK_OVERLAP")
    min_chunk_size: int = Field(100, env="MIN_CHUNK_SIZE")
    max_document_size: int = Field(52428800, env="MAX_DOCUMENT_SIZE")  # 50MB
    
    # Retrieval Configuration
    top_k: int = Field(5, env="TOP_K")
    similarity_threshold: float = Field(0.7, env="SIMILARITY_THRESHOLD")
    
    # Generation Configuration
    temperature: float = Field(0.1, env="TEMPERATURE")
    max_tokens: int = Field(500, env="MAX_TOKENS")
    
    # Local mode (no external API)
    use_local_mode: bool = Field(False, env="USE_LOCAL_MODE")
    local_embedding_model: str = Field("sentence-transformers/all-MiniLM-L6-v2", env="LOCAL_EMBEDDING_MODEL")
    
    # Caching
    enable_cache: bool = Field(True, env="ENABLE_CACHE")
    cache_ttl: int = Field(3600, env="CACHE_TTL")
    redis_host: str = Field("localhost", env="REDIS_HOST")
    redis_port: int = Field(6379, env="REDIS_PORT")
    redis_db: int = Field(0, env="REDIS_DB")
    
    # Database
    database_url: str = Field("", env="DATABASE_URL")
    
    # API Configuration
    api_host: str = Field("0.0.0.0", env="API_HOST")
    api_port: int = Field(8000, env="API_PORT")
    api_workers: int = Field(4, env="API_WORKERS")
    require_api_key: bool = Field(False, env="REQUIRE_API_KEY")
    api_key: str = Field("", env="API_KEY")
    
    # Security
    max_upload_size: int = Field(52428800, env="MAX_UPLOAD_SIZE")
    allowed_extensions: str = Field("pdf,docx,txt,md", env="ALLOWED_EXTENSIONS")
    rate_limit_per_minute: int = Field(60, env="RATE_LIMIT_PER_MINUTE")
    
    # Logging
    log_level: str = Field("INFO", env="LOG_LEVEL")
    log_file: str = Field("./logs/app.log", env="LOG_FILE")
    
    class Config:
        env_file = ".env"
        case_sensitive = False
    
    def get_allowed_extensions(self) -> list[str]:
        """Return list of allowed file extensions"""
        return [ext.strip() for ext in self.allowed_extensions.split(",")]


# Global settings instance
settings = Settings()

# Auto-tune defaults for Local Mode
if settings.use_local_mode:
    # Local hashed embeddings are noisier; use a lower threshold
    try:
        if settings.similarity_threshold > 0.4:
            settings.similarity_threshold = 0.3
    except Exception:
        pass
