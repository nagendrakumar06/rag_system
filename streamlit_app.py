"""
Streamlit UI for the RAG chat application.
Provides a simple web interface for uploading documents and chatting.
"""
import os

# Force CPU-only mode for PyTorch (must be set before importing PyTorch)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TORCH_USE_CUDA_DSA"] = "0"

import streamlit as st
import requests
import json
from typing import List, Dict
import time

# Configuration
API_BASE_URL = "http://localhost:8000"

# Page configuration
st.set_page_config(
    page_title="RAG Chat - Chat with Your Documents",
    page_icon="📚",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .source-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)


def check_api_health() -> bool:
    """Check if the API is available."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


def upload_document(file) -> Dict:
    """Upload a document to the API."""
    try:
        files = {"file": (file.name, file.getvalue(), file.type)}
        response = requests.post(
            f"{API_BASE_URL}/upload",
            files=files,
            timeout=60
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error uploading document: {str(e)}")
        return None


def send_chat_message(question: str, top_k: int = 3, similarity_threshold: float = 0.7) -> Dict:
    """Send a chat message to the API."""
    try:
        payload = {
            "question": question,
            "top_k": top_k,
            "similarity_threshold": similarity_threshold
        }
        response = requests.post(
            f"{API_BASE_URL}/chat",
            json=payload,
            timeout=120
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error sending message: {str(e)}")
        return None


def get_stats() -> Dict:
    """Get vector store statistics."""
    try:
        response = requests.get(f"{API_BASE_URL}/stats", timeout=5)
        response.raise_for_status()
        return response.json()
    except Exception:
        return {}


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "documents_uploaded" not in st.session_state:
    st.session_state.documents_uploaded = []


# Main UI
st.markdown('<div class="main-header">📚 RAG Chat</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Chat with your documents using open-source models</div>', unsafe_allow_html=True)

# Check API health
api_available = check_api_health()

if not api_available:
    st.error("⚠️ API server is not available. Please make sure the FastAPI server is running on http://localhost:8000")
    st.info("Start the server with: `uvicorn app.api:app --reload`")
    st.stop()

# Sidebar for document upload and settings
with st.sidebar:
    st.header("📄 Document Management")
    
    # Document upload
    uploaded_file = st.file_uploader(
        "Upload a document",
        type=["pdf", "docx", "txt", "md"],
        help="Supported formats: PDF, DOCX, TXT, MD"
    )
    
    if uploaded_file is not None:
        if st.button("Upload and Process", type="primary"):
            with st.spinner("Processing document..."):
                result = upload_document(uploaded_file)
                if result:
                    st.success(f"✅ {result['message']}")
                    st.session_state.documents_uploaded.append({
                        "id": result["document_id"],
                        "filename": result["filename"],
                        "chunks": result["chunks_created"]
                    })
                    st.rerun()
    
    # Show uploaded documents
    if st.session_state.documents_uploaded:
        st.subheader("Uploaded Documents")
        for doc in st.session_state.documents_uploaded:
            st.text(f"📄 {doc['filename']}")
            st.caption(f"{doc['chunks']} chunks")
    
    # Settings
    st.header("⚙️ Settings")
    top_k = st.slider("Top K chunks", 1, 10, 3, help="Number of document chunks to retrieve")
    similarity_threshold = st.slider(
        "Similarity threshold",
        0.0, 1.0, 0.7, 0.05,
        help="Minimum similarity score to include chunks"
    )
    
    # Stats
    if st.button("Refresh Stats"):
        stats = get_stats()
        if stats:
            st.subheader("📊 Statistics")
            st.metric("Total Chunks", stats.get("total_chunks", 0))


# Main chat interface
st.header("💬 Chat")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Show sources if available
        if message["role"] == "assistant" and "sources" in message:
            if message.get("sources"):
                with st.expander("📎 Sources"):
                    for idx, source in enumerate(message["sources"], 1):
                        st.markdown(f"**Source {idx}** (Relevance: {source['relevance_score']:.2f})")
                        st.markdown(f"*Document: {source['document_id']}*")
                        st.text(source["text"])

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = send_chat_message(prompt, top_k, similarity_threshold)
            
            if response:
                # Display answer
                st.markdown(response["answer"])
                
                # Show sources
                if response.get("sources"):
                    with st.expander("📎 Sources"):
                        for idx, source in enumerate(response["sources"], 1):
                            st.markdown(f"**Source {idx}** (Relevance: {source['relevance_score']:.2f})")
                            st.markdown(f"*Document: {source['document_id']}*")
                            st.text(source["text"])
                
                # Show metadata
                if response.get("metadata"):
                    with st.expander("ℹ️ Query Info"):
                        st.json(response["metadata"])
                
                # Add to chat history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response["answer"],
                    "sources": response.get("sources", []),
                    "metadata": response.get("metadata", {})
                })
            else:
                st.error("Failed to get response from the API")

# Footer
st.markdown("---")
st.caption("Powered by Ollama (LLM), HDFS (Storage), and FAISS (Vector Store) | Built with FastAPI and Streamlit")
