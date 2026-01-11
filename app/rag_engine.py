"""
RAG (Retrieval-Augmented Generation) engine.
Combines vector search with LLM generation to answer questions based on documents.
"""
from typing import List, Dict, Optional
import ollama
import tiktoken
from app.distributed_vector_store import DistributedVectorStore
from config import settings


class RAGEngine:
    """
    RAG engine that retrieves relevant context and generates answers using Ollama.
    
    The process:
    1. User asks a question
    2. Search vector store for relevant document chunks
    3. Combine chunks into context
    4. Send context + question to LLM
    5. Return answer with source citations
    """
    
    def __init__(
        self,
        vector_store: DistributedVectorStore,
        ollama_base_url: str = None,
        ollama_model: str = None
    ):
        """
        Initialize the RAG engine.
        
        Args:
            vector_store: Initialized DistributedVectorStore instance
            ollama_base_url: URL of Ollama server (defaults to config)
            ollama_model: Name of Ollama model to use (defaults to config)
        """
        self.vector_store = vector_store
        self.ollama_base_url = ollama_base_url or settings.ollama_base_url
        self.ollama_model = ollama_model or settings.ollama_model
        
        # Tokenizer for counting tokens
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        # Maximum context tokens (leave room for prompt and response)
        # Most models can handle 4K-8K tokens, using 3K for safety
        self.max_context_tokens = 3000
        
        # System prompt that guides the LLM's behavior
        self.system_prompt = """You are a helpful assistant that answers questions based on the provided context from documents.

Instructions:
- Answer questions using ONLY the information provided in the context
- If the context doesn't contain enough information, say so clearly
- Be concise but complete in your answers
- Cite which document or section you're referencing when possible
- If asked about something not in the context, politely say you don't have that information
- Do not make up information or hallucinate details not in the context"""
    
    def _count_tokens(self, text: str) -> int:
        """Count tokens in a text string."""
        return len(self.tokenizer.encode(text))
    
    def _truncate_context(self, chunks: List[Dict], max_tokens: int) -> List[Dict]:
        """
        Truncate context chunks to fit within token limit.
        
        Args:
            chunks: List of retrieved chunks
            max_tokens: Maximum number of tokens allowed
            
        Returns:
            Truncated list of chunks that fit within the limit
        """
        selected_chunks = []
        total_tokens = 0
        
        for chunk in chunks:
            chunk_tokens = self._count_tokens(chunk["text"])
            
            if total_tokens + chunk_tokens <= max_tokens:
                selected_chunks.append(chunk)
                total_tokens += chunk_tokens
            else:
                # Try to fit at least part of this chunk if we have space
                remaining_tokens = max_tokens - total_tokens
                if remaining_tokens > 100:  # Only if meaningful space remains
                    # Truncate the chunk text
                    tokens = self.tokenizer.encode(chunk["text"])
                    truncated_tokens = tokens[:remaining_tokens]
                    truncated_text = self.tokenizer.decode(truncated_tokens)
                    
                    truncated_chunk = chunk.copy()
                    truncated_chunk["text"] = truncated_text + "... [truncated]"
                    selected_chunks.append(truncated_chunk)
                break
        
        return selected_chunks
    
    def _format_context(self, chunks: List[Dict]) -> str:
        """
        Format retrieved chunks into a context string for the LLM.
        
        Args:
            chunks: List of retrieved chunks with text and metadata
            
        Returns:
            Formatted context string
        """
        if not chunks:
            return "No relevant context found."
        
        context_parts = []
        for idx, chunk in enumerate(chunks, 1):
            doc_id = chunk["metadata"].get("document_id", "unknown")
            chunk_idx = chunk["metadata"].get("chunk_index", "?")
            score = chunk.get("score", 0)
            
            context_parts.append(
                f"[Context {idx} - Source: {doc_id}, Chunk {chunk_idx}, "
                f"Relevance: {score:.2f}]\n{chunk['text']}\n"
            )
        
        return "\n".join(context_parts)
    
    def _build_prompt(self, question: str, context: str) -> str:
        """
        Build the full prompt for the LLM.
        
        Args:
            question: User's question
            context: Retrieved context from documents
            
        Returns:
            Complete prompt string
        """
        prompt = f"""You are a document-based question answering system. You MUST answer the question using ONLY the information provided in the context below. Do NOT use any prior knowledge or information not in the context.

CONTEXT (This is the ONLY source of information you can use):
{context}

QUESTION: {question}

INSTRUCTIONS:
- Answer the question using ONLY the information from the CONTEXT above
- If the CONTEXT does not contain enough information, respond with: "I cannot answer this question based on the provided context. The context does not contain sufficient information."
- Do NOT add any information, details, or facts that are not explicitly stated in the CONTEXT
- Do NOT use any knowledge from your training data
- Your answer must be strictly based on the CONTEXT provided above

ANSWER (based only on the context):"""
        
        return prompt
    
    def query(
        self,
        question: str,
        top_k: int = None,
        similarity_threshold: float = None,
        filter_metadata: Optional[Dict] = None
    ) -> Dict:
        """
        Answer a question using RAG.
        
        Args:
            question: The user's question
            top_k: Number of chunks to retrieve (defaults to config)
            similarity_threshold: Minimum similarity score (defaults to config)
            filter_metadata: Optional metadata filter for search
            
        Returns:
            Dictionary containing:
            - answer: The generated answer
            - sources: List of source chunks used
            - context_used: Whether context was found and used
            - metadata: Additional information about the query
        """
        # Use config defaults if not provided
        top_k = top_k or settings.top_k
        similarity_threshold = similarity_threshold or settings.similarity_threshold
        
        # Step 1: Retrieve relevant chunks
        retrieved_chunks = self.vector_store.search(
            query=question,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            filter_metadata=filter_metadata
        )
        
        # Step 2: Check if we found relevant context
        if not retrieved_chunks:
            return {
                "answer": "I couldn't find relevant information in the documents to answer your question. "
                         "The documents may not contain information about this topic, or the question "
                         "might be too different from the document content.",
                "sources": [],
                "context_used": False,
                "metadata": {
                    "retrieved_chunks": 0,
                    "similarity_threshold": similarity_threshold
                }
            }
        
        # Step 3: Truncate context to fit within token limits
        # Reserve tokens for prompt and response
        available_tokens = self.max_context_tokens - 500  # Reserve for prompt/response
        selected_chunks = self._truncate_context(retrieved_chunks, available_tokens)
        
        # Step 4: Format context
        context = self._format_context(selected_chunks)
        
        # Step 5: Build prompt
        prompt = self._build_prompt(question, context)
        
        # Step 6: Generate answer using Ollama
        try:
            response = ollama.generate(
                model=self.ollama_model,
                prompt=prompt,
                system=self.system_prompt,
                options={
                    "temperature": 0.1,  # Low temperature to reduce creativity and stick strictly to context
                    "top_p": 0.9,
                }
            )
            
            answer = response["response"].strip()
            
        except Exception as e:
            # Fallback if Ollama is not available or error occurs
            answer = f"Error generating response: {str(e)}. " \
                    f"Please ensure Ollama is running and the model '{self.ollama_model}' is installed."
        
        # Step 7: Prepare source information
        sources = []
        for chunk in selected_chunks:
            sources.append({
                "text": chunk["text"][:200] + "..." if len(chunk["text"]) > 200 else chunk["text"],
                "document_id": chunk["metadata"].get("document_id", "unknown"),
                "chunk_index": chunk["metadata"].get("chunk_index", "?"),
                "relevance_score": round(chunk.get("score", 0), 3)
            })
        
        return {
            "answer": answer,
            "sources": sources,
            "context_used": True,
            "metadata": {
                "retrieved_chunks": len(retrieved_chunks),
                "chunks_used": len(selected_chunks),
                "similarity_threshold": similarity_threshold,
                "model": self.ollama_model
            }
        }
    
    def generate_answer_from_chunks(
        self,
        question: str,
        chunks: List[Dict]
    ) -> Dict:
        """
        Generate an answer from provided chunks (without doing a search).
        
        Args:
            question: The user's question
            chunks: List of chunk dictionaries with 'text' and 'metadata' keys
            
        Returns:
            Dictionary containing:
            - answer: The generated answer
            - sources: List of source chunks used
            - context_used: Whether context was found and used
            - metadata: Additional information about the query
        """
        if not chunks:
            return {
                "answer": "I couldn't find relevant information in the documents to answer your question. "
                         "The documents may not contain information about this topic, or the question "
                         "might be too different from the document content.",
                "sources": [],
                "context_used": False,
                "metadata": {
                    "retrieved_chunks": 0
                }
            }
        
        # Truncate context to fit within token limits
        available_tokens = self.max_context_tokens - 500
        selected_chunks = self._truncate_context(chunks, available_tokens)
        
        # Format context
        context = self._format_context(selected_chunks)
        
        # Build prompt
        prompt = self._build_prompt(question, context)
        
        # Generate answer using Ollama
        try:
            response = ollama.generate(
                model=self.ollama_model,
                prompt=prompt,
                system=self.system_prompt,
                options={
                    "temperature": 0.1,  # Low temperature to reduce creativity and stick strictly to context
                    "top_p": 0.9,
                }
            )
            
            answer = response["response"].strip()
            
        except Exception as e:
            answer = f"Error generating response: {str(e)}. " \
                    f"Please ensure Ollama is running and the model '{self.ollama_model}' is installed."
        
        # Prepare source information
        sources = []
        for chunk in selected_chunks:
            sources.append({
                "text": chunk["text"][:200] + "..." if len(chunk["text"]) > 200 else chunk["text"],
                "document_id": chunk["metadata"].get("document_id", "unknown"),
                "chunk_index": chunk["metadata"].get("chunk_index", "?"),
                "relevance_score": round(chunk.get("score", 0), 3)
            })
        
        return {
            "answer": answer,
            "sources": sources,
            "context_used": True,
            "metadata": {
                "retrieved_chunks": len(chunks),
                "chunks_used": len(selected_chunks),
                "model": self.ollama_model
            }
        }
