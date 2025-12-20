"""Streamlit Web Interface for Document Intelligence Q&A Agent"""

import streamlit as st
import sys
from pathlib import Path
import tempfile
import time
from typing import List

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.rag_pipeline import RAGPipeline
from src.config import settings

# Page configuration
st.set_page_config(
    page_title="Document Intelligence Q&A",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .source-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .confidence-high {
        color: #00cc00;
        font-weight: bold;
    }
    .confidence-medium {
        color: #ffaa00;
        font-weight: bold;
    }
    .confidence-low {
        color: #ff0000;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def initialize_pipeline(use_local: bool):
    """Initialize RAG pipeline (cached by mode)"""
    return RAGPipeline(use_local=use_local)


def format_confidence(confidence: float) -> str:
    """Format confidence score with color"""
    if confidence >= 0.7:
        css_class = "confidence-high"
        label = "High"
    elif confidence >= 0.4:
        css_class = "confidence-medium"
        label = "Medium"
    else:
        css_class = "confidence-low"
        label = "Low"
    
    return f'<span class="{css_class}">{label} ({confidence:.2%})</span>'


def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<div class="main-header">📚 Document Intelligence Q&A Agent</div>', unsafe_allow_html=True)
    st.markdown("**Upload documents and ask questions using AI-powered search**")
    
    # Sidebar settings first (mode toggle)
    with st.sidebar:
        st.subheader("⚙️ Settings")
        use_local_mode = st.toggle("Use Local Mode (offline)", value=settings.use_local_mode, help="Disable external APIs and use local embeddings + local generator")
        top_k = st.slider("Number of sources", 1, 10, settings.top_k)
        show_sources = st.checkbox("Show source citations", value=True)

    # Initialize pipeline with selected mode
    try:
        pipeline = initialize_pipeline(use_local_mode)
    except Exception as e:
        st.error(f"Failed to initialize pipeline: {e}")
        st.info("Make sure you have set your OPENAI_API_KEY in the .env file")
        return
    
    # Sidebar for document management
    with st.sidebar:
        st.header("📁 Document Management")
        
        # File upload
        uploaded_files = st.file_uploader(
            "Upload Documents",
            type=settings.get_allowed_extensions(),
            accept_multiple_files=True,
            help="Upload PDF, DOCX, TXT, or MD files"
        )
        
        if uploaded_files:
            if st.button("Process Documents", type="primary"):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for idx, uploaded_file in enumerate(uploaded_files):
                    status_text.text(f"Processing {uploaded_file.name}...")
                    
                    # Save to temp file
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                        tmp_file.write(uploaded_file.getbuffer())
                        tmp_path = tmp_file.name
                    
                    try:
                        result = pipeline.add_document(tmp_path)
                        st.success(f"✅ {uploaded_file.name}: {result['chunks']} chunks processed")
                    except Exception as e:
                        st.error(f"❌ {uploaded_file.name}: {e}")
                    finally:
                        Path(tmp_path).unlink(missing_ok=True)
                    
                    progress_bar.progress((idx + 1) / len(uploaded_files))
                
                status_text.text("Processing complete!")
                time.sleep(1)
                status_text.empty()
                progress_bar.empty()
        
        st.divider()
        
        # Document list
        st.subheader("📄 Processed Documents")
        documents = pipeline.list_documents()
        
        if documents:
            for doc in documents:
                with st.expander(f"📄 {doc['filename']}"):
                    st.write(f"**ID:** `{doc['document_id'][:12]}...`")
                    st.write(f"**Type:** {doc['file_type']}")
                    st.write(f"**Chunks:** {doc['chunk_count']}")
                    st.write(f"**Processed:** {doc['processed_at'][:19]}")
                    
                    if st.button(f"Delete", key=f"delete_{doc['document_id']}"):
                        result = pipeline.delete_document(doc['document_id'])
                        if result['status'] == 'success':
                            st.success(result['message'])
                            st.rerun()
                        else:
                            st.error(result['message'])
        else:
            st.info("No documents uploaded yet")
        
        st.divider()
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("❓ Ask Questions")
        
        # Question input
        question = st.text_area(
            "Enter your question:",
            height=100,
            placeholder="What are the main findings in the document?"
        )
        
        col_btn1, col_btn2 = st.columns([1, 4])
        with col_btn1:
            ask_button = st.button("Get Answer", type="primary")
        with col_btn2:
            if documents:
                st.caption(f"Searching across {len(documents)} document(s)")
        
        if ask_button and question:
            if not documents:
                st.warning("Please upload and process documents first!")
            else:
                with st.spinner("🔍 Searching documents and generating answer..."):
                    start_time = time.time()
                    
                    try:
                        result = pipeline.query(
                            question=question,
                            top_k=top_k,
                            include_sources=show_sources
                        )
                        
                        elapsed_time = time.time() - start_time
                        
                        # Display answer
                        st.subheader("💡 Answer")
                        st.markdown(result['answer'])
                        
                        # Display metadata
                        col_m1, col_m2, col_m3 = st.columns(3)
                        with col_m1:
                            st.metric("Processing Time", f"{elapsed_time:.2f}s")
                        with col_m2:
                            confidence_html = format_confidence(result['confidence'])
                            st.markdown(f"**Confidence:** {confidence_html}", unsafe_allow_html=True)
                        with col_m3:
                            st.metric("Tokens Used", result.get('tokens_used', 0))
                        
                        # Display sources
                        if show_sources and result.get('sources'):
                            st.divider()
                            st.subheader("📖 Sources")
                            
                            for idx, source in enumerate(result['sources'], 1):
                                with st.expander(f"Source {idx}: {source['filename']} (Relevance: {source['similarity_score']:.2%})"):
                                    st.markdown(f"**Chunk ID:** `{source['chunk_id']}`")
                                    if 'page' in source:
                                        st.markdown(f"**Page:** {source['page']}")
                                    st.markdown("**Excerpt:**")
                                    st.markdown(f"> {source['text']}")
                    
                    except Exception as e:
                        st.error(f"Error processing query: {e}")
    
    with col2:
        st.header("ℹ️ Quick Guide")
        
        st.markdown("""
        ### How to use:
        
        1. **Upload Documents**
           - Click "Browse files" in sidebar
           - Select PDF, DOCX, TXT, or MD files
           - Click "Process Documents"
        
        2. **Ask Questions**
           - Type your question
           - Click "Get Answer"
           - Review the AI-generated response
        
        3. **Review Sources**
           - Check confidence score
           - Expand source citations
           - Verify information
        
        ### Tips:
        - ✅ Ask specific questions
        - ✅ Use natural language
        - ✅ Reference document topics
        - ❌ Avoid vague queries
        
        ### Examples:
        - "What are the key findings?"
        - "Summarize the methodology"
        - "What conclusions were drawn?"
        - "List the recommendations"
        """)
        
        st.divider()
        
        # System info
        with st.expander("🔧 System Information"):
            st.write(f"**Model:** {settings.model_name}")
            st.write(f"**Embedding:** {settings.embedding_model}")
            st.write(f"**Vector Store:** {settings.vector_store}")
            st.write(f"**Chunk Size:** {settings.chunk_size}")
            st.write(f"**Chunk Overlap:** {settings.chunk_overlap}")


if __name__ == "__main__":
    main()
