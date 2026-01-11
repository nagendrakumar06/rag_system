"""
Configuration settings for the RAG chat application.
Loads settings from environment variables with sensible defaults.
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application configuration settings."""
    
    # Ollama server configuration
    # Make sure Ollama is running locally before starting the app
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:1.5b"  # Small, efficient model. Alternatives: qwen:1.5b, llama3, mistral, phi3
    
    # Embedding model from sentence-transformers
    # all-MiniLM-L6-v2 is a good balance of speed and quality
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Document chunking parameters
    # 512 tokens per chunk with 50 token overlap works well for most documents
    chunk_size: int = 512
    chunk_overlap: int = 50
    
    # Retrieval parameters
    top_k: int = 3  # Number of chunks to retrieve
    similarity_threshold: float = 0.7  # Minimum similarity score to include
    
    # Server configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    streamlit_port: int = 8501
    
    # HDFS + FAISS Configuration
    faiss_index_path: str = "./faiss_index"
    mapping_csv_path: str = "./mapping.csv"
    embedding_dim: int = 384
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()
