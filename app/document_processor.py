"""
Document processing module for extracting text from various formats
and splitting them into manageable chunks for vector storage.
"""
import os
from typing import List, Dict
from pathlib import Path
import PyPDF2
from docx import Document
import tiktoken


class DocumentProcessor:
    """
    Handles document extraction and text chunking.
    
    Supports PDF, DOCX, and plain text files. Uses token-based chunking
    to ensure chunks fit within LLM context windows.
    """
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        """
        Initialize the document processor.
        
        Args:
            chunk_size: Target number of tokens per chunk
            chunk_overlap: Number of overlapping tokens between chunks
                          to maintain context continuity
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Use cl100k_base encoding for accurate token counting
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
    
    def extract_text(self, file_path: str) -> str:
        """
        Extract text content from a document file.
        
        Supports:
        - PDF files (.pdf)
        - Word documents (.docx, .doc)
        - Plain text files (.txt, .md)
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Extracted text content as a string
            
        Raises:
            ValueError: If file format is not supported or file cannot be read
        """
        file_path = Path(file_path)
        file_ext = file_path.suffix.lower()
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if file_ext == '.pdf':
            return self._extract_from_pdf(file_path)
        elif file_ext in ['.docx', '.doc']:
            return self._extract_from_docx(file_path)
        elif file_ext in ['.txt', '.md']:
            return self._extract_from_text(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_ext}. "
                           f"Supported formats: PDF, DOCX, TXT, MD")
    
    def _extract_from_pdf(self, file_path: Path) -> str:
        """Extract text from a PDF file."""
        text = ""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                num_pages = len(pdf_reader.pages)
                
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text.strip():
                        text += page_text + "\n"
        except Exception as e:
            raise ValueError(f"Error reading PDF file {file_path}: {str(e)}")
        
        if not text.strip():
            raise ValueError(f"PDF file {file_path} appears to be empty or unreadable")
        
        return text.strip()
    
    def _extract_from_docx(self, file_path: Path) -> str:
        """Extract text from a Word document."""
        try:
            doc = Document(file_path)
            text_parts = []
            
            # Extract text from paragraphs
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text_parts.append(paragraph.text)
            
            # Optionally extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join([cell.text.strip() for cell in row.cells])
                    if row_text.strip():
                        text_parts.append(row_text)
            
            text = "\n".join(text_parts)
        except Exception as e:
            raise ValueError(f"Error reading DOCX file {file_path}: {str(e)}")
        
        if not text.strip():
            raise ValueError(f"DOCX file {file_path} appears to be empty")
        
        return text.strip()
    
    def _extract_from_text(self, file_path: Path) -> str:
        """Extract text from a plain text file."""
        try:
            # Try UTF-8 first, fallback to latin-1 if needed
            encodings = ['utf-8', 'latin-1', 'cp1252']
            text = None
            
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as file:
                        text = file.read()
                    break
                except UnicodeDecodeError:
                    continue
            
            if text is None:
                raise ValueError(f"Could not decode text file {file_path}")
                
        except Exception as e:
            raise ValueError(f"Error reading text file {file_path}: {str(e)}")
        
        if not text.strip():
            raise ValueError(f"Text file {file_path} appears to be empty")
        
        return text.strip()
    
    def chunk_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        """
        Split text into overlapping chunks based on token count.
        
        Chunks are created with overlap to maintain context between adjacent
        chunks. This helps when a piece of information spans chunk boundaries.
        
        Args:
            text: The text content to chunk
            metadata: Optional metadata dictionary to attach to each chunk
                     (e.g., source filename, page number)
        
        Returns:
            List of dictionaries, each containing:
            - text: The chunk text content
            - metadata: Dictionary with chunk information and any provided metadata
        """
        if not text or not text.strip():
            return []
        
        # Tokenize the entire text
        tokens = self.tokenizer.encode(text)
        
        if len(tokens) == 0:
            return []
        
        chunks = []
        start_idx = 0
        
        while start_idx < len(tokens):
            # Calculate end index for this chunk
            end_idx = min(start_idx + self.chunk_size, len(tokens))
            
            # Extract chunk tokens and decode back to text
            chunk_tokens = tokens[start_idx:end_idx]
            chunk_text = self.tokenizer.decode(chunk_tokens)
            
            # Create chunk metadata
            chunk_metadata = {
                "chunk_index": len(chunks),
                "start_token": start_idx,
                "end_token": end_idx,
                "total_tokens": len(tokens),
                "chunk_tokens": len(chunk_tokens),
            }
            
            # Merge with provided metadata
            if metadata:
                chunk_metadata.update(metadata)
            
            chunks.append({
                "text": chunk_text,
                "metadata": chunk_metadata
            })
            
            # Move start index forward, accounting for overlap
            # This ensures we don't lose context at chunk boundaries
            start_idx += self.chunk_size - self.chunk_overlap
            
            # Safety check to prevent infinite loops
            if start_idx <= chunks[-1]["metadata"]["start_token"]:
                start_idx = chunks[-1]["metadata"]["end_token"]
        
        return chunks
