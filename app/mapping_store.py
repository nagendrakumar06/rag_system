"""
CSV mapping store for mapping between HDFS paths and FAISS IDs.

Maintains a CSV file that maps:
- FAISS ID -> HDFS path -> Document ID -> Chunk Index
"""
import csv
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional
import os


class MappingStore:
    """
    Manages CSV-based mapping between HDFS paths and FAISS IDs.
    
    CSV structure:
    faiss_id, document_id, chunk_index, hdfs_path, filename, embedding_dim, created_at
    """
    
    def __init__(self, csv_path: str = "./mapping.csv"):
        """
        Initialize mapping store.
        
        Args:
            csv_path: Path to CSV mapping file
        """
        self.csv_path = Path(csv_path)
        self.df = None
        self._load_mapping()
    
    def _load_mapping(self):
        """Load mapping from CSV file."""
        if self.csv_path.exists():
            try:
                self.df = pd.read_csv(self.csv_path)
                print(f"Loaded {len(self.df)} mappings from {self.csv_path}")
            except Exception as e:
                print(f"Error loading mapping: {e}. Starting with empty mapping.")
                self._create_empty_mapping()
        else:
            self._create_empty_mapping()
    
    def _create_empty_mapping(self):
        """Create empty mapping DataFrame."""
        self.df = pd.DataFrame(columns=[
            'faiss_id',
            'document_id',
            'chunk_index',
            'hdfs_path',
            'filename',
            'embedding_dim',
            'created_at'
        ])
        print("Created new empty mapping")
    
    def add_mapping(
        self,
        faiss_id: int,
        document_id: str,
        chunk_index: int,
        hdfs_path: str,
        filename: str,
        embedding_dim: int = 384
    ) -> None:
        """
        Add a mapping entry.
        
        Args:
            faiss_id: FAISS index ID
            document_id: Document identifier
            chunk_index: Chunk index within document
            hdfs_path: HDFS path to the chunk text
            filename: Original filename
            embedding_dim: Embedding dimension
        """
        import datetime
        
        new_row = {
            'faiss_id': faiss_id,
            'document_id': document_id,
            'chunk_index': chunk_index,
            'hdfs_path': hdfs_path,
            'filename': filename,
            'embedding_dim': embedding_dim,
            'created_at': datetime.datetime.now().isoformat()
        }
        
        # Append to DataFrame
        self.df = pd.concat([self.df, pd.DataFrame([new_row])], ignore_index=True)
        
        # Save to CSV
        self._save_mapping()
    
    def add_mappings(
        self,
        mappings: List[Dict]
    ) -> None:
        """
        Add multiple mappings at once.
        
        Args:
            mappings: List of mapping dictionaries
        """
        import datetime
        
        new_rows = []
        for mapping in mappings:
            row = {
                'faiss_id': mapping.get('faiss_id'),
                'document_id': mapping.get('document_id'),
                'chunk_index': mapping.get('chunk_index'),
                'hdfs_path': mapping.get('hdfs_path'),
                'filename': mapping.get('filename'),
                'embedding_dim': mapping.get('embedding_dim', 384),
                'created_at': datetime.datetime.now().isoformat()
            }
            new_rows.append(row)
        
        new_df = pd.DataFrame(new_rows)
        self.df = pd.concat([self.df, new_df], ignore_index=True)
        
        # Save to CSV
        self._save_mapping()
    
    def get_hdfs_path(self, faiss_id: int) -> Optional[str]:
        """
        Get HDFS path for a FAISS ID.
        
        Args:
            faiss_id: FAISS index ID
        
        Returns:
            HDFS path or None if not found
        """
        result = self.df[self.df['faiss_id'] == faiss_id]
        if not result.empty:
            return result['hdfs_path'].values[0]
        return None
    
    def get_faiss_ids(self, document_id: str) -> List[int]:
        """
        Get all FAISS IDs for a document.
        
        Args:
            document_id: Document identifier
        
        Returns:
            List of FAISS IDs
        """
        result = self.df[self.df['document_id'] == document_id]
        return result['faiss_id'].tolist()
    
    def get_mapping(self, faiss_id: int) -> Optional[Dict]:
        """
        Get full mapping information for a FAISS ID.
        
        Args:
            faiss_id: FAISS index ID
        
        Returns:
            Mapping dictionary or None
        """
        result = self.df[self.df['faiss_id'] == faiss_id]
        if not result.empty:
            return result.iloc[0].to_dict()
        return None
    
    def get_all_mappings(self, document_id: Optional[str] = None) -> List[Dict]:
        """
        Get all mappings, optionally filtered by document_id.
        
        Args:
            document_id: Optional document ID filter
        
        Returns:
            List of mapping dictionaries
        """
        if document_id:
            result = self.df[self.df['document_id'] == document_id]
        else:
            result = self.df
        
        return result.to_dict('records')
    
    def delete_mappings(self, document_id: str) -> int:
        """
        Delete all mappings for a document.
        
        Args:
            document_id: Document identifier
        
        Returns:
            Number of mappings deleted
        """
        before_count = len(self.df)
        self.df = self.df[self.df['document_id'] != document_id]
        after_count = len(self.df)
        deleted = before_count - after_count
        
        if deleted > 0:
            self._save_mapping()
        
        return deleted
    
    def _save_mapping(self):
        """Save mapping to CSV file."""
        self.df.to_csv(self.csv_path, index=False)
    
    def get_stats(self) -> Dict:
        """
        Get statistics about the mapping.
        
        Returns:
            Dictionary with statistics
        """
        return {
            "total_mappings": len(self.df),
            "unique_documents": self.df['document_id'].nunique() if not self.df.empty else 0,
            "csv_path": str(self.csv_path),
            "file_size": self.csv_path.stat().st_size if self.csv_path.exists() else 0
        }
