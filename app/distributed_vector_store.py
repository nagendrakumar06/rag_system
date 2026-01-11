"""
Distributed vector store using HDFS, FAISS, and CSV mapping.

Architecture:
- Raw documents: Stored in HDFS (or local filesystem in local mode)
- Embeddings: Stored in FAISS index
- Mapping: CSV file mapping FAISS IDs to HDFS paths
"""
import os

# Force CPU-only mode for PyTorch (must be set before importing PyTorch)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TORCH_USE_CUDA_DSA"] = "0"

from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer
from app.hdfs_storage import HDFSStorage
from app.faiss_store import FAISSStore
from app.mapping_store import MappingStore
from app.document_processor import DocumentProcessor


class DistributedVectorStore:
    """
    Distributed vector store combining HDFS, FAISS, and CSV mapping.
    
    All components are free and open-source:
    - HDFS: Apache Hadoop (free)
    - FAISS: Facebook AI Similarity Search (free)
    - CSV: Standard file format (free)
    """
    
    def __init__(
        self,
        hdfs_url: Optional[str] = None,
        hdfs_local_mode: bool = True,
        faiss_index_path: str = "./faiss_index",
        mapping_csv_path: str = "./mapping.csv",
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedding_dim: int = 384
    ):
        """
        Initialize distributed vector store.
        
        Args:
            hdfs_url: HDFS URL (if None and local_mode=True, uses local filesystem)
            hdfs_local_mode: Use local filesystem instead of HDFS cluster
            faiss_index_path: Path to FAISS index directory
            mapping_csv_path: Path to CSV mapping file
            embedding_model_name: Name of embedding model
            embedding_dim: Dimension of embeddings
        """
        # Initialize components
        self.hdfs = HDFSStorage(hdfs_url=hdfs_url, local_mode=hdfs_local_mode)
        self.faiss = FAISSStore(dimension=embedding_dim, index_path=faiss_index_path)
        self.mapping = MappingStore(csv_path=mapping_csv_path)
        
        # Load embedding model (force CPU to avoid CUDA compatibility issues)
        print(f"Loading embedding model: {embedding_model_name}")
        self.embedding_model = SentenceTransformer(embedding_model_name, device='cpu')
        print("Embedding model loaded successfully")
        
        # Try to load existing FAISS index
        self.faiss.load_index()
    
    def add_documents(
        self,
        chunks: List[Dict],
        document_id: str,
        filename: str
    ) -> None:
        """
        Add document chunks to the distributed store.
        
        Process:
        1. Store chunk texts in HDFS
        2. Generate embeddings
        3. Store embeddings in FAISS
        4. Create mappings in CSV
        
        Args:
            chunks: List of chunk dictionaries with 'text' and 'metadata' keys
            document_id: Unique document identifier
            filename: Original filename
        """
        if not chunks:
            return
        
        print(f"Adding {len(chunks)} chunks from document {document_id}")
        
        # Prepare data
        texts = [chunk["text"] for chunk in chunks]
        metadatas = []
        hdfs_paths = []
        
        # Step 1: Store chunk texts in HDFS
        for idx, chunk in enumerate(chunks):
            # Store text in HDFS
            chunk_filename = f"{document_id}_chunk_{idx}.txt"
            hdfs_path = self.hdfs.store_text(
                document_id=document_id,
                text=chunk["text"],
                filename=chunk_filename
            )
            hdfs_paths.append(hdfs_path)
            
            # Prepare metadata
            metadata = chunk.get("metadata", {}).copy()
            metadata["document_id"] = document_id
            metadata["chunk_index"] = idx
            metadata["hdfs_path"] = hdfs_path
            metadatas.append(metadata)
        
        # Step 2: Generate embeddings
        print("Generating embeddings...")
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        ).tolist()
        
        # Step 3: Store embeddings in FAISS
        print("Storing embeddings in FAISS...")
        faiss_ids = self.faiss.add_embeddings(embeddings, metadatas)
        
        # Step 4: Create mappings in CSV
        print("Creating mappings in CSV...")
        mappings = []
        for idx, (faiss_id, hdfs_path, chunk) in enumerate(zip(faiss_ids, hdfs_paths, chunks)):
            mappings.append({
                "faiss_id": faiss_id,
                "document_id": document_id,
                "chunk_index": idx,
                "hdfs_path": hdfs_path,
                "filename": filename,
                "embedding_dim": self.faiss.dimension
            })
        
        self.mapping.add_mappings(mappings)
        
        # Save FAISS index
        self.faiss.save_index()
        
        print(f"Successfully added {len(chunks)} chunks from document {document_id}")
    
    def search(
        self,
        query: str,
        top_k: int = 3,
        similarity_threshold: float = 0.7,
        filter_metadata: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Search for similar document chunks.
        
        Process:
        1. Generate query embedding
        2. Search in FAISS
        3. Get HDFS paths from CSV mapping
        4. Retrieve text from HDFS
        
        Args:
            query: Search query text
            top_k: Number of top results
            similarity_threshold: Minimum similarity (converted to distance threshold)
            filter_metadata: Optional metadata filter (not fully supported yet)
        
        Returns:
            List of dictionaries with text, metadata, and scores
        """
        # Step 1: Generate query embedding
        query_embedding = self.embedding_model.encode(
            query,
            convert_to_numpy=True
        ).tolist()
        
        # Step 2: Search in FAISS
        # Convert similarity threshold to distance threshold
        # similarity = 1 / (1 + distance), so distance = (1/similarity) - 1
        distance_threshold = (1.0 / similarity_threshold) - 1.0 if similarity_threshold > 0 else None
        
        faiss_results = self.faiss.search(
            query_embedding=query_embedding,
            top_k=top_k * 2,  # Get more results to filter
            distance_threshold=distance_threshold
        )
        
        # Step 3 & 4: Get HDFS paths and retrieve texts
        retrieved_chunks = []
        
        for result in faiss_results[:top_k]:
            faiss_id = result["faiss_id"]
            
            # Get mapping
            mapping = self.mapping.get_mapping(faiss_id)
            if not mapping:
                continue
            
            # Retrieve text from HDFS
            try:
                text = self.hdfs.retrieve_text(mapping["hdfs_path"])
            except Exception as e:
                print(f"Error retrieving text from HDFS: {e}")
                continue
            
            # Combine results
            retrieved_chunks.append({
                "text": text,
                "metadata": result["metadata"],
                "score": result["similarity"],
                "distance": result["distance"],
                "faiss_id": faiss_id,
                "hdfs_path": mapping["hdfs_path"]
            })
        
        # Sort by similarity (highest first)
        retrieved_chunks.sort(key=lambda x: x["score"], reverse=True)
        
        return retrieved_chunks
    
    def delete_document(self, document_id: str) -> None:
        """
        Delete a document and all its chunks.
        
        Args:
            document_id: Document identifier
        """
        # Get all FAISS IDs for this document
        faiss_ids = self.mapping.get_faiss_ids(document_id)
        
        if faiss_ids:
            # Mark as deleted in FAISS (metadata)
            self.faiss.delete_vectors(faiss_ids)
            
            # Delete mappings from CSV
            self.mapping.delete_mappings(document_id)
            
            # Delete from HDFS
            self.hdfs.delete_document(document_id)
            
            print(f"Deleted document {document_id} ({len(faiss_ids)} chunks)")
        else:
            print(f"Document {document_id} not found")
    
    def get_collection_stats(self) -> Dict:
        """
        Get statistics about the distributed store.
        
        Returns:
            Dictionary with statistics from all components
        """
        faiss_stats = self.faiss.get_stats()
        mapping_stats = self.mapping.get_stats()
        hdfs_docs = self.hdfs.list_documents()
        
        return {
            "total_vectors": faiss_stats["total_vectors"],
            "total_mappings": mapping_stats["total_mappings"],
            "unique_documents": mapping_stats["unique_documents"],
            "hdfs_documents": len(hdfs_docs),
            "embedding_dimension": faiss_stats["dimension"],
            "faiss_index_type": faiss_stats["index_type"]
        }
    
    def save_all(self):
        """Save all components (FAISS index and CSV mapping)."""
        self.faiss.save_index()
        print("All data saved successfully")
