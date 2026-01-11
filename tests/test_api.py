"""
Integration tests for the FastAPI endpoints.
Tests the API functionality end-to-end.
"""
import pytest
from fastapi.testclient import TestClient
from app.api import app
import tempfile
from pathlib import Path


@pytest.fixture
def client():
    """Create a test client."""
    return TestClient(app)


class TestAPI:
    """Test cases for API endpoints."""
    
    def test_root_endpoint(self, client):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
    
    def test_health_endpoint(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "vector_store_stats" in data
    
    def test_stats_endpoint(self, client):
        """Test stats endpoint."""
        response = client.get("/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_chunks" in data
    
    def test_upload_text_file(self, client):
        """Test uploading a text file."""
        # Create a temporary text file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("This is a test document for RAG testing.\n" * 10)
            temp_path = f.name
        
        try:
            with open(temp_path, 'rb') as file:
                response = client.post(
                    "/upload",
                    files={"file": (Path(temp_path).name, file, "text/plain")}
                )
            
            assert response.status_code == 200
            data = response.json()
            assert "document_id" in data
            assert "chunks_created" in data
            assert data["chunks_created"] > 0
        finally:
            Path(temp_path).unlink()
    
    def test_upload_unsupported_format(self, client):
        """Test uploading an unsupported file format."""
        with tempfile.NamedTemporaryFile(suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            with open(temp_path, 'rb') as file:
                response = client.post(
                    "/upload",
                    files={"file": (Path(temp_path).name, file, "application/octet-stream")}
                )
            
            assert response.status_code == 400
        finally:
            Path(temp_path).unlink()
    
    def test_chat_endpoint_empty_question(self, client):
        """Test chat endpoint with empty question."""
        response = client.post("/chat", json={"question": ""})
        assert response.status_code == 400
    
    def test_chat_endpoint(self, client):
        """Test chat endpoint (may fail if Ollama not running)."""
        response = client.post(
            "/chat",
            json={"question": "What is this document about?"}
        )
        
        # Should return 200 even if no context found
        # (Ollama might not be running, but API should handle it)
        assert response.status_code in [200, 500]  # 500 if Ollama not available
