"""
Unit tests for distributed vector store (HDFS + FAISS + CSV).
Tests embedding storage and retrieval functionality.
"""
import pytest
import tempfile
import shutil
from pathlib import Path
from app.distributed_vector_store import DistributedVectorStore


class TestDistributedVectorStore:
    """Test cases for DistributedVectorStore."""
    
    @pytest.fixture
    def temp_storage_path(self):
        """Create temporary storage paths."""
        temp_dir = tempfile.mkdtemp()
        yield {
            "faiss_path": str(Path(temp_dir) / "faiss_index"),
            "csv_path": str(Path(temp_dir) / "mapping.csv"),
            "hdfs_path": str(Path(temp_dir) / "hdfs_storage")
        }
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    @pytest.fixture
    def vector_store(self, temp_storage_path):
        """Create a distributed vector store instance for testing."""
        return DistributedVectorStore(
            hdfs_local_mode=True,
            faiss_index_path=temp_storage_path["faiss_path"],
            mapping_csv_path=temp_storage_path["csv_path"],
            embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
            embedding_dim=384
        )
    
    def test_add_documents(self, vector_store):
        """Test adding documents to the distributed store."""
        chunks = [
            {
                "text": "This is a test document about artificial intelligence.",
                "metadata": {"source": "test1"}
            },
            {
                "text": "Machine learning is a subset of AI.",
                "metadata": {"source": "test1"}
            }
        ]
        
        vector_store.add_documents(chunks, "doc1", "test.txt")
        
        stats = vector_store.get_collection_stats()
        assert stats["total_vectors"] == 2
        assert stats["total_mappings"] == 2
    
    def test_search(self, vector_store):
        """Test searching the distributed store."""
        # Add some documents
        chunks = [
            {
                "text": "Python is a programming language used for data science.",
                "metadata": {"topic": "programming"}
            },
            {
                "text": "JavaScript is used for web development.",
                "metadata": {"topic": "programming"}
            },
            {
                "text": "Cooking recipes require precise measurements.",
                "metadata": {"topic": "cooking"}
            }
        ]
        
        vector_store.add_documents(chunks, "doc1", "test.txt")
        
        # Search for programming-related content
        results = vector_store.search("programming languages", top_k=2)
        
        assert len(results) > 0
        assert all("text" in result for result in results)
        assert all("score" in result for result in results)
        assert all("metadata" in result for result in results)
    
    def test_get_collection_stats(self, vector_store):
        """Test getting collection statistics."""
        stats = vector_store.get_collection_stats()
        
        assert "total_vectors" in stats
        assert "total_mappings" in stats
        assert "unique_documents" in stats
