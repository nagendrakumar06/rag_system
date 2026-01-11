"""
Simple script to upload documents to the RAG system.

Usage:
    python upload_document.py path/to/document.pdf
    python upload_document.py path/to/document.txt
"""
import os
import sys
from pathlib import Path

# Force CPU-only mode for PyTorch
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TORCH_USE_CUDA_DSA"] = "0"

import uuid
from app.document_processor import DocumentProcessor
from app.distributed_vector_store import DistributedVectorStore
from config import settings


def upload_document(file_path: str):
    """
    Upload and index a document.
    
    Args:
        file_path: Path to the document file (PDF, DOCX, TXT, MD)
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        print(f"Error: File not found: {file_path}")
        return
    
    print(f"Processing document: {file_path.name}")
    print("=" * 60)
    
    # Initialize components
    print("Initializing components...")
    processor = DocumentProcessor(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap
    )
    
    vector_store = DistributedVectorStore(
        hdfs_local_mode=True,
        faiss_index_path=settings.faiss_index_path,
        mapping_csv_path=settings.mapping_csv_path,
        embedding_model_name=settings.embedding_model,
        embedding_dim=settings.embedding_dim
    )
    
    # Generate document ID
    document_id = f"doc_{uuid.uuid4().hex[:8]}"
    filename = file_path.name
    
    try:
        # Step 1: Extract text
        print(f"\nStep 1: Extracting text from {filename}...")
        text = processor.extract_text(str(file_path))
        print(f"Extracted {len(text)} characters")
        
        # Step 2: Chunk text
        print(f"\nStep 2: Chunking text...")
        chunks = processor.chunk_text(text, metadata={"source": filename})
        print(f"Created {len(chunks)} chunks")
        
        # Step 3: Add to vector store (creates HDFS, FAISS, CSV automatically)
        print(f"\nStep 3: Adding to vector store...")
        print("  - Storing in HDFS...")
        print("  - Generating embeddings...")
        print("  - Storing in FAISS...")
        print("  - Creating CSV mappings...")
        
        vector_store.add_documents(chunks, document_id, filename)
        
        # Get stats
        stats = vector_store.get_collection_stats()
        
        print("\n" + "=" * 60)
        print("SUCCESS! Document uploaded and indexed.")
        print("=" * 60)
        print(f"Document ID: {document_id}")
        print(f"Filename: {filename}")
        print(f"Chunks created: {len(chunks)}")
        print(f"\nTotal vectors in index: {stats['total_vectors']}")
        print(f"Total documents: {stats['unique_documents']}")
        print("\nYou can now query this document using:")
        print(f"  python rag_retrieval.py --query \"Your question\"")
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main():
    """Main function."""
    if len(sys.argv) < 2:
        print("Usage: python upload_document.py <file_path>")
        print("\nExample:")
        print("  python upload_document.py document.pdf")
        print("  python upload_document.py document.txt")
        sys.exit(1)
    
    file_path = sys.argv[1]
    upload_document(file_path)


if __name__ == "__main__":
    main()
