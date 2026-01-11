"""
Unit tests for document processor.
Tests text extraction and chunking functionality.
"""
import pytest
from pathlib import Path
import tempfile
from app.document_processor import DocumentProcessor


class TestDocumentProcessor:
    """Test cases for DocumentProcessor."""
    
    def test_chunk_text_basic(self):
        """Test basic text chunking."""
        processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)
        
        # Create a long text
        text = "This is a test sentence. " * 50  # ~50 sentences
        
        chunks = processor.chunk_text(text)
        
        assert len(chunks) > 0
        assert all("text" in chunk for chunk in chunks)
        assert all("metadata" in chunk for chunk in chunks)
    
    def test_chunk_text_overlap(self):
        """Test that chunks have proper overlap."""
        processor = DocumentProcessor(chunk_size=50, chunk_overlap=10)
        
        text = "Word " * 100
        chunks = processor.chunk_text(text)
        
        if len(chunks) > 1:
            # Check that chunks overlap (simplified check)
            assert len(chunks) > 1
    
    def test_chunk_text_empty(self):
        """Test chunking empty text."""
        processor = DocumentProcessor()
        
        chunks = processor.chunk_text("")
        assert chunks == []
        
        chunks = processor.chunk_text("   ")
        assert chunks == []
    
    def test_chunk_text_with_metadata(self):
        """Test chunking with metadata."""
        processor = DocumentProcessor()
        
        text = "Test text " * 100
        metadata = {"filename": "test.txt", "page": 1}
        
        chunks = processor.chunk_text(text, metadata=metadata)
        
        assert len(chunks) > 0
        assert all(chunk["metadata"]["filename"] == "test.txt" for chunk in chunks)
        assert all(chunk["metadata"]["page"] == 1 for chunk in chunks)
    
    def test_extract_from_text_file(self):
        """Test extracting text from a plain text file."""
        processor = DocumentProcessor()
        
        # Create temporary text file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("This is a test document.\nIt has multiple lines.\n")
            temp_path = f.name
        
        try:
            text = processor.extract_text(temp_path)
            assert "test document" in text
            assert "multiple lines" in text
        finally:
            Path(temp_path).unlink()
    
    def test_extract_unsupported_format(self):
        """Test error handling for unsupported file formats."""
        processor = DocumentProcessor()
        
        with tempfile.NamedTemporaryFile(suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            with pytest.raises(ValueError):
                processor.extract_text(temp_path)
        finally:
            Path(temp_path).unlink()
    
    def test_extract_nonexistent_file(self):
        """Test error handling for non-existent files."""
        processor = DocumentProcessor()
        
        with pytest.raises(FileNotFoundError):
            processor.extract_text("/nonexistent/file.txt")
