"""
HDFS storage module for storing raw documents.

Uses pyarrow or hdfs3 for HDFS connectivity.
For local development, can use local filesystem as HDFS.
"""
import os
from pathlib import Path
from typing import Optional
import shutil


class HDFSStorage:
    """
    Handles storage and retrieval of raw documents in HDFS.
    
    For local development without HDFS cluster, uses local filesystem.
    For production, connects to HDFS cluster.
    """
    
    def __init__(self, hdfs_url: Optional[str] = None, local_mode: bool = True):
        """
        Initialize HDFS storage.
        
        Args:
            hdfs_url: HDFS URL (e.g., "hdfs://namenode:9000")
                     If None and local_mode=True, uses local filesystem
            local_mode: If True, use local filesystem instead of HDFS
        """
        self.hdfs_url = hdfs_url
        self.local_mode = local_mode
        
        if local_mode:
            # Use local filesystem as HDFS
            self.base_path = Path("./hdfs_storage")
            self.base_path.mkdir(exist_ok=True)
            self.documents_path = self.base_path / "documents"
            self.documents_path.mkdir(exist_ok=True)
            print("HDFS Storage initialized in local mode (using local filesystem)")
        else:
            # Connect to actual HDFS
            try:
                from hdfs3 import HDFileSystem
                self.hdfs = HDFileSystem(host=hdfs_url or "localhost", port=9000)
                print(f"HDFS Storage initialized: {hdfs_url}")
            except ImportError:
                raise ImportError(
                    "hdfs3 package required for HDFS mode. "
                    "Install with: pip install hdfs3"
                )
    
    def store_document(
        self,
        document_id: str,
        file_path: str,
        filename: str
    ) -> str:
        """
        Store a document in HDFS.
        
        Args:
            document_id: Unique document identifier
            file_path: Local path to the file
            filename: Original filename
        
        Returns:
            HDFS path where document is stored
        """
        if self.local_mode:
            # Store in local filesystem
            doc_dir = self.documents_path / document_id
            doc_dir.mkdir(exist_ok=True)
            
            dest_path = doc_dir / filename
            shutil.copy2(file_path, dest_path)
            
            hdfs_path = f"/documents/{document_id}/{filename}"
            return hdfs_path
        else:
            # Store in actual HDFS
            hdfs_path = f"/documents/{document_id}/{filename}"
            self.hdfs.put(file_path, hdfs_path)
            return hdfs_path
    
    def store_text(
        self,
        document_id: str,
        text: str,
        filename: str
    ) -> str:
        """
        Store extracted text in HDFS.
        
        Args:
            document_id: Unique document identifier
            text: Text content to store
            filename: Original filename
        
        Returns:
            HDFS path where text is stored
        """
        if self.local_mode:
            # Store in local filesystem
            doc_dir = self.documents_path / document_id
            doc_dir.mkdir(exist_ok=True)
            
            text_file = doc_dir / f"{filename}.txt"
            with open(text_file, 'w', encoding='utf-8') as f:
                f.write(text)
            
            hdfs_path = f"/documents/{document_id}/{filename}.txt"
            return hdfs_path
        else:
            # Store in actual HDFS
            hdfs_path = f"/documents/{document_id}/{filename}.txt"
            # Write to local temp file first, then upload
            temp_file = f"/tmp/{document_id}_{filename}.txt"
            with open(temp_file, 'w', encoding='utf-8') as f:
                f.write(text)
            self.hdfs.put(temp_file, hdfs_path)
            os.remove(temp_file)
            return hdfs_path
    
    def retrieve_document(self, hdfs_path: str) -> str:
        """
        Retrieve document from HDFS to local temporary file.
        
        Args:
            hdfs_path: HDFS path to the document
        
        Returns:
            Local temporary file path
        """
        if self.local_mode:
            # Get from local filesystem
            # Remove leading / and convert to local path
            local_path = hdfs_path.lstrip('/')
            full_path = self.base_path / local_path
            
            if not full_path.exists():
                raise FileNotFoundError(f"Document not found: {hdfs_path}")
            
            return str(full_path)
        else:
            # Get from actual HDFS
            temp_file = f"/tmp/{os.path.basename(hdfs_path)}"
            self.hdfs.get(hdfs_path, temp_file)
            return temp_file
    
    def retrieve_text(self, hdfs_path: str) -> str:
        """
        Retrieve text content from HDFS.
        
        Args:
            hdfs_path: HDFS path to the text file
        
        Returns:
            Text content
        """
        if self.local_mode:
            # Get from local filesystem
            local_path = hdfs_path.lstrip('/')
            full_path = self.base_path / local_path
            
            if not full_path.exists():
                raise FileNotFoundError(f"Text file not found: {hdfs_path}")
            
            with open(full_path, 'r', encoding='utf-8') as f:
                return f.read()
        else:
            # Get from actual HDFS
            with self.hdfs.open(hdfs_path, 'r') as f:
                return f.read().decode('utf-8')
    
    def delete_document(self, document_id: str) -> bool:
        """
        Delete a document and all its files from HDFS.
        
        Args:
            document_id: Document identifier
        
        Returns:
            True if deleted successfully
        """
        if self.local_mode:
            # Delete from local filesystem
            doc_dir = self.documents_path / document_id
            if doc_dir.exists():
                shutil.rmtree(doc_dir)
                return True
            return False
        else:
            # Delete from actual HDFS
            hdfs_path = f"/documents/{document_id}"
            if self.hdfs.exists(hdfs_path):
                self.hdfs.rm(hdfs_path, recursive=True)
                return True
            return False
    
    def list_documents(self) -> list:
        """
        List all document IDs stored in HDFS.
        
        Returns:
            List of document IDs
        """
        if self.local_mode:
            # List from local filesystem
            if not self.documents_path.exists():
                return []
            return [d.name for d in self.documents_path.iterdir() if d.is_dir()]
        else:
            # List from actual HDFS
            hdfs_path = "/documents"
            if not self.hdfs.exists(hdfs_path):
                return []
            return [os.path.basename(p) for p in self.hdfs.ls(hdfs_path)]
