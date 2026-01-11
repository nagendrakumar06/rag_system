"""
FAISS storage module for storing and searching embeddings.

FAISS (Facebook AI Similarity Search) is a free, open-source library
for efficient similarity search and clustering of dense vectors.
"""
import os
import numpy as np
from typing import List, Dict, Optional, Tuple
from pathlib import Path


class FAISSStore:
    """
    Manages vector storage and retrieval using FAISS.
    
    FAISS is free and open-source, no subscription required.
    Uses IndexFlatL2 for exact search (can be upgraded to IndexIVFFlat for speed).
    """
    
    def __init__(
        self,
        dimension: int = 384,
        index_path: Optional[str] = None,
        use_gpu: bool = False
    ):
        """
        Initialize FAISS store.
        
        Args:
            dimension: Dimension of embedding vectors (default: 384 for all-MiniLM-L6-v2)
            index_path: Path to save/load FAISS index
            use_gpu: Whether to use GPU (requires faiss-gpu and CUDA)
        """
        try:
            import faiss
            self.faiss = faiss
        except ImportError:
            raise ImportError(
                "FAISS package required. Install with: pip install faiss-cpu "
                "(or faiss-gpu for GPU support)"
            )
        
        self.dimension = dimension
        self.index_path = index_path or "./faiss_index"
        self.use_gpu = use_gpu
        
        # Create index directory
        Path(self.index_path).mkdir(parents=True, exist_ok=True)
        
        # Initialize FAISS index
        # IndexFlatL2: Exact L2 distance search (slower but accurate)
        # For faster search with large datasets, use IndexIVFFlat
        if use_gpu:
            res = faiss.StandardGpuResources()
            cpu_index = faiss.IndexFlatL2(dimension)
            self.index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
            print("FAISS initialized with GPU support")
        else:
            self.index = faiss.IndexFlatL2(dimension)
            print("FAISS initialized with CPU (IndexFlatL2)")
        
        # Metadata storage (separate from FAISS index)
        self.metadata = []
        self.metadata_path = os.path.join(self.index_path, "metadata.npy")
        
        # Load existing metadata if available
        self._load_metadata()
    
    def _load_metadata(self):
        """Load metadata from disk."""
        if os.path.exists(self.metadata_path):
            self.metadata = np.load(self.metadata_path, allow_pickle=True).tolist()
            print(f"Loaded {len(self.metadata)} existing vectors from metadata")
    
    def _save_metadata(self):
        """Save metadata to disk."""
        np.save(self.metadata_path, np.array(self.metadata, dtype=object))
    
    def add_embeddings(
        self,
        embeddings: List[List[float]],
        metadatas: List[Dict]
    ) -> List[int]:
        """
        Add embeddings to FAISS index.
        
        Args:
            embeddings: List of embedding vectors
            metadatas: List of metadata dictionaries (one per embedding)
        
        Returns:
            List of FAISS IDs (indices) for the added embeddings
        """
        if not embeddings:
            return []
        
        # Convert to numpy array
        vectors = np.array(embeddings, dtype=np.float32)
        
        # Validate dimensions
        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dimension}, "
                f"got {vectors.shape[1]}"
            )
        
        # Get starting index (current number of vectors)
        start_idx = self.index.ntotal
        
        # Add to FAISS index
        self.index.add(vectors)
        
        # Store metadata
        for metadata in metadatas:
            self.metadata.append(metadata)
        
        # Save metadata
        self._save_metadata()
        
        # Return FAISS IDs (indices)
        faiss_ids = list(range(start_idx, start_idx + len(embeddings)))
        
        print(f"Added {len(embeddings)} embeddings to FAISS index (total: {self.index.ntotal})")
        
        return faiss_ids
    
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        distance_threshold: Optional[float] = None
    ) -> List[Dict]:
        """
        Search for similar vectors in FAISS index.
        
        Args:
            query_embedding: Query vector
            top_k: Number of top results to return
            distance_threshold: Maximum distance (L2) to include results
        
        Returns:
            List of dictionaries with:
            - faiss_id: Index in FAISS
            - distance: L2 distance (lower is better)
            - metadata: Associated metadata
        """
        if self.index.ntotal == 0:
            return []
        
        # Convert query to numpy array
        query = np.array([query_embedding], dtype=np.float32)
        
        # Validate dimension
        if query.shape[1] != self.dimension:
            raise ValueError(
                f"Query dimension mismatch: expected {self.dimension}, "
                f"got {query.shape[1]}"
            )
        
        # Search in FAISS
        # Returns: distances (L2), indices (FAISS IDs)
        distances, indices = self.index.search(query, min(top_k, self.index.ntotal))
        
        # Process results
        results = []
        for i, (idx, dist) in enumerate(zip(indices[0], distances[0])):
            # Filter by distance threshold if provided
            if distance_threshold is not None and dist > distance_threshold:
                continue
            
            faiss_id = int(idx)
            
            # Get metadata
            metadata = self.metadata[faiss_id] if faiss_id < len(self.metadata) else {}
            
            results.append({
                "faiss_id": faiss_id,
                "distance": float(dist),
                "similarity": 1.0 / (1.0 + dist),  # Convert distance to similarity
                "metadata": metadata
            })
        
        return results
    
    def get_embedding(self, faiss_id: int) -> Optional[np.ndarray]:
        """
        Retrieve embedding vector by FAISS ID.
        
        Args:
            faiss_id: FAISS index ID
        
        Returns:
            Embedding vector or None if not found
        """
        if faiss_id >= self.index.ntotal:
            return None
        
        # FAISS doesn't have direct get, so we need to reconstruct
        # This is a limitation - we'd need to store vectors separately for retrieval
        # For now, return None (embeddings are not directly retrievable)
        return None
    
    def save_index(self, path: Optional[str] = None):
        """
        Save FAISS index to disk.
        
        Args:
            path: Optional custom path (defaults to self.index_path)
        """
        save_path = path or os.path.join(self.index_path, "index.faiss")
        self.faiss.write_index(self.index, save_path)
        self._save_metadata()
        print(f"FAISS index saved to {save_path}")
    
    def load_index(self, path: Optional[str] = None):
        """
        Load FAISS index from disk.
        
        Args:
            path: Optional custom path (defaults to self.index_path)
        """
        load_path = path or os.path.join(self.index_path, "index.faiss")
        
        if not os.path.exists(load_path):
            print(f"Index file not found: {load_path}. Starting with empty index.")
            return
        
        self.index = self.faiss.read_index(load_path)
        self._load_metadata()
        print(f"FAISS index loaded from {load_path} (total vectors: {self.index.ntotal})")
    
    def get_stats(self) -> Dict:
        """
        Get statistics about the FAISS index.
        
        Returns:
            Dictionary with statistics
        """
        return {
            "total_vectors": self.index.ntotal,
            "dimension": self.dimension,
            "index_type": type(self.index).__name__,
            "metadata_count": len(self.metadata),
            "index_path": self.index_path
        }
    
    def delete_vectors(self, faiss_ids: List[int]):
        """
        Delete vectors from index by FAISS IDs.
        
        Note: FAISS doesn't support direct deletion efficiently.
        This would require rebuilding the index.
        For now, mark as deleted in metadata.
        
        Args:
            faiss_ids: List of FAISS IDs to delete
        """
        # Mark as deleted in metadata
        for faiss_id in faiss_ids:
            if faiss_id < len(self.metadata):
                self.metadata[faiss_id]["deleted"] = True
        
        self._save_metadata()
        print(f"Marked {len(faiss_ids)} vectors as deleted in metadata")
