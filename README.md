# RAG Implementation Approach

## Quick Setup & Run Sequence

1. Install dependencies: `pip install -r requirements.txt`
2. Download data: `python download_data.py`
3. Start Ollama: `ollama serve` (keep running)
4. Pull model: `ollama pull qwen2.5:1.5b`
5. Upload documents: `python upload_document.py data/machine_learning.txt`
6. Query: `python rag_retrieval.py --interactive`

## Architecture Overview

```
User Query → Semantic Search (FAISS) → Cross-Encoder Reranking → LLM (Ollama) → Answer
                ↓                              ↓
         HDFS (raw text)              CSV Mapping (FAISS↔HDFS)
```

**Components:**
- **HDFS**: Raw document text storage (local filesystem)
- **FAISS**: Vector embeddings for similarity search
- **CSV**: Mapping between FAISS IDs and HDFS paths
- **Bi-encoder**: Fast semantic search (sentence-transformers/all-MiniLM-L6-v2)
- **Cross-encoder**: Accurate reranking (cross-encoder/ms-marco-MiniLM-L-6-v2)
- **LLM**: Qwen 2.5 1.5B via Ollama

## RAG/LLM Design Decisions

### Chunking Strategy
- **Size**: 512 tokens per chunk
- **Overlap**: 50 tokens
- **Why**: Balances context completeness with retrieval precision

### Embedding Choice
- **Bi-encoder**: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions)
- **Why**: Fast, good quality, CPU-friendly
- **Cross-encoder**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Why**: Better relevance scoring for reranking

### Prompt Structure
- **System prompt**: Strict context-only instructions with few-shot examples
- **Temperature**: 0.1 (low creativity, high precision)
- **Why**: Prevents hallucination, enforces answer from retrieved chunks only

### Guardrails
1. **Similarity threshold**: Filters low-relevance results (default: 0.5)
2. **Two-stage retrieval**: Semantic search + cross-encoder reranking
3. **Answer validation**: Checks source support and detects potential hallucinations
4. **Strict context adherence**: System prompt explicitly forbids prior knowledge usage

## Key Technical Decisions

1. **HDFS + FAISS + CSV** (instead of ChromaDB)
   - **Why**: Free, open-source, scalable, separates raw data from embeddings

2. **CPU-only mode**
   - **Why**: Works on any machine, no GPU required, avoids CUDA compatibility issues

3. **Two-stage retrieval**
   - **Why**: Fast semantic search gets candidates, cross-encoder improves precision

4. **Qwen 2.5 1.5B model**
   - **Why**: Small, fast, free, open-source, sufficient for RAG tasks

5. **Distributed storage architecture**
   - **Why**: Scalable, allows independent scaling of storage and compute

## Future Improvements

1. **Hybrid search**: Combine semantic + keyword search
2. **Query expansion**: Improve query understanding with synonyms/related terms
3. **Better chunking**: Semantic chunking instead of fixed-size
4. **Caching**: Cache frequent queries and embeddings
5. **Evaluation metrics**: Add automated RAG evaluation pipeline
6. **Multi-modal**: Support images and tables in documents
7. **Conversation memory**: Maintain context across multiple questions
