"""
RAG Retrieval with Cross-Encoder Reranking and Quality Evaluation.

This script provides a command-line interface for RAG retrieval with:
- Two-stage retrieval (semantic search + cross-encoder reranking)
- Quality evaluation metrics
- Answer validation
- Few-shot examples in prompts

Usage:
    python rag_retrieval.py --query "your question"
    python rag_retrieval.py --config config.json
    python rag_retrieval.py --query "your question" --output results.json
"""
import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple

# Force CPU-only mode for PyTorch (must be set before importing PyTorch)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TORCH_USE_CUDA_DSA"] = "0"

from sentence_transformers import CrossEncoder
import ollama
import tiktoken

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from app.distributed_vector_store import DistributedVectorStore
from app.rag_engine import RAGEngine
from config import settings


class CrossEncoderReranker:
    """
    Cross-encoder reranker for improving retrieval precision.
    
    Uses a pretrained cross-encoder model to rerank candidates
    from semantic search, providing more accurate relevance scoring.
    """
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", silent: bool = False):
        """
        Initialize the cross-encoder reranker.
        
        Args:
            model_name: Name of the cross-encoder model to use
            silent: If True, suppress print statements
        """
        self.silent = silent
        if not self.silent:
            print(f"Loading cross-encoder model: {model_name}")
        self.model = CrossEncoder(model_name, device='cpu')
        if not self.silent:
            print("Cross-encoder model loaded successfully")
    
    def rerank(
        self,
        query: str,
        candidates: List[Dict],
        top_n: int = 3
    ) -> List[Dict]:
        """
        Rerank candidates using cross-encoder.
        
        Args:
            query: The search query
            candidates: List of candidate chunks with 'text' key
            top_n: Number of top results to return after reranking
        
        Returns:
            Reranked list of candidates with 'rerank_score' added
        """
        if not candidates:
            return []
        
        # Create query-candidate pairs for cross-encoder
        # Cross-encoder takes (query, document) pairs
        pairs = [[query, candidate["text"]] for candidate in candidates]
        
        # Get reranking scores (higher is better)
        scores = self.model.predict(pairs)
        
        # Add rerank scores to candidates
        for i, candidate in enumerate(candidates):
            candidate["rerank_score"] = float(scores[i])
            # Store original semantic score for comparison
            if "score" not in candidate:
                candidate["score"] = 0.0
        
        # Sort by rerank score (descending)
        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        
        # Return top-N results
        return candidates[:top_n]


class QualityEvaluator:
    """
    Evaluates answer quality and retrieval effectiveness.
    
    Provides metrics for:
    - Answer-source alignment
    - Relevance scoring
    - Confidence estimation
    - Reranking improvement
    """
    
    def __init__(self):
        """Initialize the quality evaluator."""
        pass
    
    def evaluate_retrieval(
        self,
        semantic_results: List[Dict],
        reranked_results: List[Dict],
        similarity_threshold: float = 0.7
    ) -> Dict:
        """
        Evaluate retrieval quality.
        
        Args:
            semantic_results: Results from semantic search
            reranked_results: Results after reranking
            similarity_threshold: Minimum similarity threshold
        
        Returns:
            Dictionary with evaluation metrics
        """
        metrics = {
            "candidates_retrieved": len(semantic_results),
            "final_results": len(reranked_results),
            "avg_semantic_score": 0.0,
            "avg_rerank_score": 0.0,
            "reranking_improvement": False,
            "high_quality_results": 0
        }
        
        if semantic_results:
            metrics["avg_semantic_score"] = sum(
                r.get("score", 0.0) for r in semantic_results
            ) / len(semantic_results)
        
        if reranked_results:
            metrics["avg_rerank_score"] = sum(
                r.get("rerank_score", 0.0) for r in reranked_results
            ) / len(reranked_results)
            
            # Count high-quality results (rerank score > 0.5)
            metrics["high_quality_results"] = sum(
                1 for r in reranked_results if r.get("rerank_score", 0.0) > 0.5
            )
            
            # Check if reranking improved results
            if semantic_results and reranked_results:
                top_semantic = semantic_results[0].get("score", 0.0)
                top_rerank = reranked_results[0].get("rerank_score", 0.0)
                # Normalize for comparison (rerank scores are typically 0-1)
                metrics["reranking_improvement"] = (
                    metrics["avg_rerank_score"] > metrics["avg_semantic_score"] * 0.8
                )
        
        return metrics
    
    def evaluate_answer_quality(
        self,
        answer: str,
        sources: List[Dict],
        query: str
    ) -> Dict:
        """
        Evaluate answer quality based on sources.
        
        Args:
            answer: The generated answer
            sources: List of source chunks used
            query: The original query
        
        Returns:
            Dictionary with quality metrics
        """
        metrics = {
            "has_source_citations": False,
            "source_coverage": 0.0,
            "avg_source_relevance": 0.0,
            "confidence_score": 0.0,
            "num_sources": len(sources)
        }
        
        if not sources:
            return metrics
        
        # Check if answer mentions sources or citations
        answer_lower = answer.lower()
        metrics["has_source_citations"] = any(
            word in answer_lower for word in ["source", "document", "according", "reference"]
        )
        
        # Calculate average source relevance
        if sources:
            metrics["avg_source_relevance"] = sum(
                s.get("rerank_score", s.get("score", 0.0)) for s in sources
            ) / len(sources)
        
        # Calculate confidence score
        # Based on: number of sources, relevance scores, and answer-source alignment
        confidence_factors = [
            min(len(sources) / 3.0, 1.0),  # More sources = higher confidence (capped at 3)
            metrics["avg_source_relevance"],  # Higher relevance = higher confidence
            1.0 if metrics["has_source_citations"] else 0.7  # Citations = higher confidence
        ]
        metrics["confidence_score"] = sum(confidence_factors) / len(confidence_factors)
        
        # Estimate source coverage (simplified)
        # In a real implementation, you'd check if answer claims are in sources
        metrics["source_coverage"] = min(metrics["confidence_score"] * 1.2, 1.0)
        
        return metrics
    
    def validate_answer(
        self,
        answer: str,
        sources: List[Dict],
        query: str
    ) -> Dict:
        """
        Validate answer against sources.
        
        Args:
            answer: The generated answer
            sources: List of source chunks
            query: The original query
        
        Returns:
            Dictionary with validation results
        """
        validation = {
            "is_supported": True,
            "potential_hallucinations": [],
            "source_mentions": 0,
            "warnings": []
        }
        
        if not sources:
            validation["is_supported"] = False
            validation["warnings"].append("No sources available for validation")
            return validation
        
        # Check for source mentions in answer
        answer_lower = answer.lower()
        for source in sources:
            doc_id = source.get("metadata", {}).get("document_id", "")
            if doc_id.lower() in answer_lower:
                validation["source_mentions"] += 1
        
        # Basic hallucination detection
        # Check if answer is too long compared to sources (potential fabrication)
        total_source_length = sum(len(s.get("text", "")) for s in sources)
        if len(answer) > total_source_length * 2:
            validation["warnings"].append(
                "Answer is significantly longer than source content - verify accuracy"
            )
        
        # Check if answer directly addresses the query
        query_words = set(query.lower().split())
        answer_words = set(answer_lower.split())
        query_coverage = len(query_words.intersection(answer_words)) / max(len(query_words), 1)
        
        if query_coverage < 0.3:
            validation["warnings"].append(
                "Answer may not directly address the query"
            )
        
        return validation


class EnhancedRAGRetrieval:
    """
    Enhanced RAG retrieval with cross-encoder reranking and quality evaluation.
    
    Implements two-stage retrieval:
    1. Semantic search (bi-encoder) - fast, gets many candidates
    2. Cross-encoder reranking - accurate, gets best candidates
    """
    
    def __init__(
        self,
        vector_store: DistributedVectorStore,
        ollama_base_url: str = None,
        ollama_model: str = None,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        silent: bool = False
    ):
        """
        Initialize enhanced RAG retrieval system.
        
        Args:
            vector_store: Initialized DistributedVectorStore instance
            ollama_base_url: URL of Ollama server
            ollama_model: Name of Ollama model
            reranker_model: Name of cross-encoder model for reranking
            silent: If True, suppress print statements
        """
        self.vector_store = vector_store
        self.silent = silent
        self.reranker = CrossEncoderReranker(reranker_model, silent=silent)
        self.evaluator = QualityEvaluator()
        
        # Initialize RAG engine for answer generation
        self.rag_engine = RAGEngine(
            vector_store=vector_store,
            ollama_base_url=ollama_base_url,
            ollama_model=ollama_model
        )
        
        # Enhanced system prompt - STRICT: Only use provided context, no prior knowledge
        self.system_prompt = """You are a document-based question answering system. You MUST answer questions using ONLY the information explicitly provided in the context below.

CRITICAL RULES:
1. You MUST use ONLY the information from the provided context. Do NOT use any prior knowledge, training data, or information not in the context.
2. If the context does not contain enough information to answer the question, you MUST respond with: "I cannot answer this question based on the provided context. The context does not contain sufficient information."
3. Do NOT add any information, details, or facts that are not explicitly stated in the context.
4. Do NOT make inferences beyond what is directly stated in the context.
5. If you are unsure or the context is ambiguous, state that clearly.
6. You MUST NOT hallucinate, invent, or assume any information not present in the context.

Your response must be grounded entirely in the provided context. Any deviation from this rule is a critical error."""
    
    def retrieve_with_reranking(
        self,
        query: str,
        semantic_top_k: int = 20,
        rerank_top_n: int = 3,
        similarity_threshold: float = 0.5,
        generate_answer: bool = True
    ) -> Dict:
        """
        Perform two-stage retrieval with reranking.
        
        Args:
            query: The search query
            semantic_top_k: Number of candidates from semantic search
            rerank_top_n: Number of final results after reranking
            similarity_threshold: Minimum similarity for semantic search
            generate_answer: Whether to generate answer using LLM
        
        Returns:
            Dictionary with retrieval results, evaluation metrics, and answer
        """
        if not self.silent:
            print(f"\nQuery: {query}")
            print(f"Retrieval parameters: semantic_top_k={semantic_top_k}, rerank_top_n={rerank_top_n}")
        
        # Stage 1: Semantic search (bi-encoder)
        if not self.silent:
            print("\nStage 1: Semantic Search...")
        semantic_results = self.vector_store.search(
            query=query,
            top_k=semantic_top_k,
            similarity_threshold=similarity_threshold
        )
        
        if not semantic_results:
            result = {
                "query": query,
                "semantic_results": [],
                "reranked_results": [],
                "evaluation": {
                    "retrieval_metrics": {"candidates_retrieved": 0, "final_results": 0},
                    "answer_quality": {"confidence_score": 0.0},
                    "validation": {"is_supported": False}
                },
                "error": "No relevant documents found"
            }
            # Only include answer if answer generation was requested
            if generate_answer:
                result["answer"] = "I couldn't find relevant information in the documents to answer your question."
            return result
        
        if not self.silent:
            print(f"   Retrieved {len(semantic_results)} candidates")
        
        # Stage 2: Cross-encoder reranking
        if not self.silent:
            print("\nStage 2: Cross-Encoder Reranking...")
        reranked_results = self.reranker.rerank(
            query=query,
            candidates=semantic_results,
            top_n=rerank_top_n
        )
        
        if not self.silent:
            print(f"   Reranked to top {len(reranked_results)} results")
        
        # Evaluate retrieval quality
        retrieval_metrics = self.evaluator.evaluate_retrieval(
            semantic_results=semantic_results,
            reranked_results=reranked_results,
            similarity_threshold=similarity_threshold
        )
        
        # Generate answer if requested
        answer = None
        answer_quality = None
        validation = None
        
        if generate_answer and reranked_results:
            if not self.silent:
                print("\nGenerating answer...")
            
            # Use reranked results directly for answer generation
            result = self.rag_engine.generate_answer_from_chunks(
                question=query,
                chunks=reranked_results
            )
            
            answer = result.get("answer", "")
            sources = result.get("sources", [])
            
            # Evaluate answer quality
            answer_quality = self.evaluator.evaluate_answer_quality(
                answer=answer,
                sources=reranked_results,  # Use reranked results
                query=query
            )
            
            # Validate answer
            validation = self.evaluator.validate_answer(
                answer=answer,
                sources=reranked_results,
                query=query
            )
            
            if not self.silent:
                print("   Answer generated")
        
        # Compile results
        results = {
            "query": query,
            "semantic_results": [
                {
                    "text": r["text"][:200] + "..." if len(r["text"]) > 200 else r["text"],
                    "score": r.get("score", 0.0),
                    "metadata": r.get("metadata", {})
                }
                for r in semantic_results[:5]  # Show top 5 for comparison
            ],
            "reranked_results": [
                {
                    "text": r["text"][:200] + "..." if len(r["text"]) > 200 else r["text"],
                    "semantic_score": r.get("score", 0.0),
                    "rerank_score": r.get("rerank_score", 0.0),
                    "improvement": r.get("rerank_score", 0.0) - r.get("score", 0.0) * 0.8,  # Normalized comparison
                    "metadata": r.get("metadata", {})
                }
                for r in reranked_results
            ],
            "evaluation": {
                "retrieval_metrics": retrieval_metrics,
                "answer_quality": answer_quality or {},
                "validation": validation or {}
            }
        }
        
        if answer:
            results["answer"] = answer
        
        return results


def load_config(config_path: str) -> Dict:
    """
    Load configuration from JSON file.
    
    Args:
        config_path: Path to config JSON file
    
    Returns:
        Dictionary with configuration
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    return config


def print_results(results: Dict, verbose: bool = True):
    """
    Print retrieval results in a readable format.
    
    Args:
        results: Results dictionary from retrieve_with_reranking
        verbose: Whether to print detailed information
    """
    print("\n" + "="*80)
    print("RAG RETRIEVAL RESULTS")
    print("="*80)
    
    print(f"\nQuery: {results['query']}")
    
    if "answer" in results:
        print(f"\nAnswer:")
        print(f"   {results['answer']}")
    
    # Show reranked results
    if results.get("reranked_results"):
        print(f"\nTop Results (After Reranking):")
        for i, result in enumerate(results["reranked_results"], 1):
            print(f"\n   Result {i}:")
            print(f"   Semantic Score: {result['semantic_score']:.4f}")
            print(f"   Rerank Score: {result['rerank_score']:.4f}")
            print(f"   Improvement: {result['improvement']:+.4f}")
            print(f"   Text: {result['text']}")
            if verbose:
                print(f"   Source: {result['metadata'].get('document_id', 'unknown')}")
    
    # Show evaluation metrics
    if results.get("evaluation"):
        eval_data = results["evaluation"]
        
        print(f"\nEvaluation Metrics:")
        
        # Retrieval metrics
        if "retrieval_metrics" in eval_data:
            rm = eval_data["retrieval_metrics"]
            print(f"   Candidates Retrieved: {rm.get('candidates_retrieved', 0)}")
            print(f"   Final Results: {rm.get('final_results', 0)}")
            print(f"   Avg Semantic Score: {rm.get('avg_semantic_score', 0.0):.4f}")
            print(f"   Avg Rerank Score: {rm.get('avg_rerank_score', 0.0):.4f}")
            print(f"   Reranking Improved: {'Yes' if rm.get('reranking_improvement') else 'No'}")
            print(f"   High Quality Results: {rm.get('high_quality_results', 0)}")
        
        # Answer quality (only show if answer exists)
        if "answer" in results and "answer_quality" in eval_data and eval_data["answer_quality"]:
            aq = eval_data["answer_quality"]
            # Only show if there's meaningful data (not all zeros)
            if aq.get('confidence_score', 0.0) > 0 or aq.get('num_sources', 0) > 0:
                print(f"\n   Answer Quality:")
                print(f"   Confidence Score: {aq.get('confidence_score', 0.0):.4f}")
                print(f"   Source Coverage: {aq.get('source_coverage', 0.0):.4f}")
                print(f"   Has Citations: {'Yes' if aq.get('has_source_citations') else 'No'}")
                print(f"   Avg Source Relevance: {aq.get('avg_source_relevance', 0.0):.4f}")
        
        # Validation (only show if answer exists)
        if "answer" in results and "validation" in eval_data and eval_data["validation"]:
            val = eval_data["validation"]
            # Only show if there's meaningful data
            if val.get('source_mentions', 0) > 0 or val.get('warnings'):
                print(f"\n   Validation:")
                print(f"   Is Supported: {'Yes' if val.get('is_supported') else 'No'}")
                print(f"   Source Mentions: {val.get('source_mentions', 0)}")
                if val.get("warnings"):
                    print(f"   Warnings:")
                    for warning in val["warnings"]:
                        print(f"     - {warning}")
    
    print("\n" + "="*80)


def run_interactive_mode():
    """Run interactive conversational mode."""
    print("=" * 80)
    print("RAG Conversational Assistant - Interactive Mode")
    print("=" * 80)
    print("Type your questions. Type 'quit', 'exit', or 'q' to exit.")
    print("=" * 80)
    print()
    
    # Initialize components (suppress prints during initialization)
    import io
    from contextlib import redirect_stdout
    
    print("Initializing system...", end="", flush=True)
    
    # Suppress prints during initialization
    f = io.StringIO()
    with redirect_stdout(f):
        vector_store = DistributedVectorStore(
            hdfs_local_mode=True,
            faiss_index_path=settings.faiss_index_path,
            mapping_csv_path=settings.mapping_csv_path,
            embedding_model_name=settings.embedding_model,
            embedding_dim=settings.embedding_dim
        )
        
        rag_retrieval = EnhancedRAGRetrieval(
            vector_store=vector_store,
            ollama_base_url=settings.ollama_base_url,
            ollama_model=settings.ollama_model,
            silent=True  # Suppress all intermediate prints
        )
    
    print(" Ready!")
    print("System ready! Ask your questions.\n")
    
    # Interactive loop
    while True:
        try:
            # Get user input
            query = input("You: ").strip()
            
            # Check for exit commands
            if query.lower() in ['quit', 'exit', 'q', 'bye']:
                print("\nGoodbye!")
                break
            
            # Skip empty queries
            if not query:
                continue
            
            # Perform retrieval (silent mode - no intermediate prints)
            try:
                results = rag_retrieval.retrieve_with_reranking(
                    query=query,
                    semantic_top_k=20,
                    rerank_top_n=3,
                    similarity_threshold=0.5,
                    generate_answer=True
                )
                
                # Print only the answer
                answer = results.get("answer", "")
                if answer:
                    print(f"\nAssistant: {answer}\n")
                else:
                    error_msg = results.get("error", "I couldn't find relevant information to answer your question.")
                    print(f"\nAssistant: {error_msg}\n")
                    
            except Exception as e:
                print(f"\nAssistant: Error processing your question: {str(e)}\n")
                
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except EOFError:
            print("\n\nGoodbye!")
            break


def main():
    """Main function for command-line interface."""
    parser = argparse.ArgumentParser(
        description="RAG Retrieval with Cross-Encoder Reranking and Quality Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python rag_retrieval.py --query "What is machine learning?"
  python rag_retrieval.py --interactive  # Interactive conversational mode
  python rag_retrieval.py --config query_config.json
  python rag_retrieval.py --query "What is RAG?" --output results.json
  python rag_retrieval.py --query "Explain vector databases" --semantic_top_k 30 --rerank_top_n 5
        """
    )
    
    parser.add_argument(
        "--query",
        type=str,
        help="Direct query text"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        help="Path to config JSON file"
    )
    
    parser.add_argument(
        "--semantic_top_k",
        type=int,
        default=20,
        help="Number of candidates from semantic search (default: 20)"
    )
    
    parser.add_argument(
        "--rerank_top_n",
        type=int,
        default=3,
        help="Number of final results after reranking (default: 3)"
    )
    
    parser.add_argument(
        "--similarity_threshold",
        type=float,
        default=0.5,
        help="Minimum similarity threshold for semantic search (default: 0.5)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        help="Save results to JSON file"
    )
    
    parser.add_argument(
        "--no-answer",
        action="store_true",
        help="Skip answer generation, only perform retrieval"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Print detailed results (default: True)"
    )
    
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Interactive conversational mode - ask multiple questions"
    )
    
    args = parser.parse_args()
    
    # Interactive mode doesn't need query
    if args.interactive:
        # Run interactive mode
        run_interactive_mode()
        return
    
    # Validate arguments for non-interactive mode
    if not args.query and not args.config:
        parser.error("Either --query or --config must be provided (or use --interactive)")
    
    # Load configuration
    if args.config:
        if not os.path.exists(args.config):
            print(f"Error: Config file not found: {args.config}")
            sys.exit(1)
        config = load_config(args.config)
        query = config.get("query", "")
        semantic_top_k = config.get("semantic_top_k", args.semantic_top_k)
        rerank_top_n = config.get("rerank_top_n", args.rerank_top_n)
        similarity_threshold = config.get("similarity_threshold", args.similarity_threshold)
    else:
        query = args.query
        semantic_top_k = args.semantic_top_k
        rerank_top_n = args.rerank_top_n
        similarity_threshold = args.similarity_threshold
    
    if not query:
        print("Error: Query cannot be empty")
        sys.exit(1)
    
    # Initialize components
    silent_mode = args.interactive if hasattr(args, 'interactive') else False
    if not silent_mode:
        print("Initializing RAG retrieval system...")
    vector_store = DistributedVectorStore(
        hdfs_local_mode=True,
        faiss_index_path=settings.faiss_index_path,
        mapping_csv_path=settings.mapping_csv_path,
        embedding_model_name=settings.embedding_model,
        embedding_dim=settings.embedding_dim
    )
    
    rag_retrieval = EnhancedRAGRetrieval(
        vector_store=vector_store,
        ollama_base_url=settings.ollama_base_url,
        ollama_model=settings.ollama_model,
        silent=silent_mode
    )
    
    # Perform retrieval
    try:
        results = rag_retrieval.retrieve_with_reranking(
            query=query,
            semantic_top_k=semantic_top_k,
            rerank_top_n=rerank_top_n,
            similarity_threshold=similarity_threshold,
            generate_answer=not args.no_answer
        )
        
        # Print results
        if args.verbose:
            print_results(results, verbose=True)
        
        # Save to file if requested
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"\nResults saved to: {args.output}")
        
        print("\nRetrieval complete!")
        
    except Exception as e:
        print(f"\nError during retrieval: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
