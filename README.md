# 📚 Document Intelligence Q&A Agent

**A Retrieval-Augmented Generation (RAG) system that answers questions based on uploaded documents using AI**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## 🎯 Project Overview
This is a production-ready Q&A system that implements the Retrieval-Augmented Generation (RAG) pattern. Users can upload documents (PDF, DOCX, TXT) and ask natural language questions about their content. The system intelligently retrieves relevant document sections and generates accurate, context-aware answers using OpenAI's GPT models.

## ✨ Key Features
- **Multi-Format Support**: Handles PDF, DOCX, TXT, and Markdown files
- **Intelligent Chunking**: Smart document segmentation with overlap for context preservation
- **Vector Search**: Uses FAISS/ChromaDB for efficient similarity search
- **RAG Pipeline**: Implements full Retrieval-Augmented Generation workflow
- **Confidence Scoring**: Shows how confident the AI is in its answers
- **Source Citation**: References exact document sections used for answers
- **Web Interface**: Clean Streamlit UI for easy interaction
- **API Endpoints**: REST API for integration with other systems

## 🏗️ Architecture

```
┌─────────────┐
│   User      │
└──────┬──────┘
       │
       ▼
┌─────────────────────────────────────────┐
│         Frontend (Streamlit)            │
│  - Document Upload                      │
│  - Question Input                       │
│  - Answer Display                       │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│        API Layer (FastAPI)              │
│  - /upload                              │
│  - /query                               │
│  - /health                              │
└──────────────┬──────────────────────────┘
               │
      ┌────────┴────────┐
      ▼                 ▼
┌─────────────┐   ┌─────────────┐
│  Document   │   │   Query     │
│  Processor  │   │   Engine    │
└──────┬──────┘   └──────┬──────┘
       │                 │
       ▼                 ▼
┌─────────────┐   ┌─────────────┐
│  Embedding  │◄──┤   Vector    │
│  Generator  │   │   Store     │
│  (OpenAI)   │   │ (FAISS/     │
└─────────────┘   │  ChromaDB)  │
                  └──────┬──────┘
                         │
                         ▼
                  ┌─────────────┐
                  │   LLM       │
                  │  (GPT-4)    │
                  └─────────────┘
```

### RAG Pipeline Flow

1. **Document Ingestion**
   - Upload → Parse → Extract Text → Clean

2. **Chunking**
   - Split into overlapping chunks (default: 1000 tokens, 200 overlap)
   - Preserve semantic boundaries (paragraphs, sentences)

3. **Embedding**
   - Generate vector embeddings using OpenAI's text-embedding-ada-002
   - Store in vector database with metadata

4. **Retrieval**
   - Convert user query to embedding
   - Perform similarity search (top-k relevant chunks)
   - Rank and filter by relevance threshold

5. **Generation**
   - Construct prompt with retrieved context
   - Query GPT-4 for answer
   - Post-process and format response

## 🛠️ Tech Stack

### Backend
- **Python 3.9+**: Core programming language
- **FastAPI**: High-performance API framework
- **LangChain**: RAG orchestration and LLM integration
- **OpenAI API**: GPT-4 for generation, Ada for embeddings

### Vector Database
- **FAISS**: Facebook's similarity search library (default)
- **ChromaDB**: Alternative persistent vector store
- **Pinecone**: Cloud-hosted option (optional)

### Document Processing
- **PyPDF2/pdfplumber**: PDF parsing
- **python-docx**: DOCX file handling
- **Markdown**: Native markdown support
- **BeautifulSoup4**: HTML cleaning

### Frontend
- **Streamlit**: Interactive web interface
- **Plotly**: Visualization for confidence scores

### Infrastructure
- **Docker**: Containerization
- **Redis**: Caching layer (optional)
- **PostgreSQL**: Document metadata storage (optional)

## 📦 Installation

### Prerequisites
- Python 3.9 or higher
- pip package manager
- OpenAI API key

### Quick Start

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/document-intelligence-agent.git
cd document-intelligence-agent
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

Required environment variables:
```env
OPENAI_API_KEY=your_api_key_here
VECTOR_STORE=faiss  # or chromadb
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
MODEL_NAME=gpt-4
EMBEDDING_MODEL=text-embedding-ada-002
```

5. **Run the application**

For Streamlit UI:
```bash
streamlit run app.py
```

For API server:
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

## 🚀 Usage

### Web Interface

1. **Upload Documents**
   - Click "Upload Documents" button
   - Select PDF, DOCX, TXT, or MD files
   - Wait for processing confirmation

2. **Ask Questions**
   - Type your question in natural language
   - Click "Get Answer" or press Enter
   - View answer with source citations

3. **Review Sources**
   - Expand "Sources" section
   - See exact document excerpts used
   - Check confidence scores

### API Usage

#### Upload Document
```bash
curl -X POST "http://localhost:8000/upload" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@document.pdf"
```

Response:
```json
{
  "document_id": "doc_123456",
  "filename": "document.pdf",
  "status": "processed",
  "chunks": 45,
  "timestamp": "2025-12-19T10:30:00Z"
}
```

#### Query Documents
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the main findings?",
    "document_ids": ["doc_123456"],
    "top_k": 5
  }'
```

Response:
```json
{
  "answer": "The main findings indicate...",
  "confidence": 0.92,
  "sources": [
    {
      "document_id": "doc_123456",
      "chunk_id": "chunk_12",
      "text": "According to our analysis...",
      "page": 5,
      "relevance_score": 0.95
    }
  ],
  "processing_time": 1.23
}
```

### Python SDK

```python
from document_qa import DocumentQA

# Initialize the agent
qa_agent = DocumentQA(
    openai_api_key="your_key",
    vector_store="faiss"
)

# Upload and process documents
doc_id = qa_agent.add_document("path/to/document.pdf")

# Ask questions
response = qa_agent.query(
    question="What is the project timeline?",
    document_ids=[doc_id],
    top_k=5
)

print(f"Answer: {response['answer']}")
print(f"Confidence: {response['confidence']}")
print(f"Sources: {len(response['sources'])} chunks")
```

## 📁 Project Structure

```
document-intelligence-agent/
├── app.py                      # Streamlit web interface
├── requirements.txt            # Python dependencies
├── .env.example               # Environment variables template
├── Dockerfile                 # Container configuration
├── docker-compose.yml         # Multi-container setup
│
├── src/
│   ├── __init__.py
│   ├── document_processor.py  # Document parsing and chunking
│   ├── embeddings.py          # Embedding generation
│   ├── vector_store.py        # Vector database operations
│   ├── retriever.py           # Similarity search logic
│   ├── generator.py           # LLM answer generation
│   ├── rag_pipeline.py        # End-to-end RAG orchestration
│   └── config.py              # Configuration management
│
├── api/
│   ├── __init__.py
│   ├── main.py                # FastAPI application
│   ├── routes.py              # API endpoints
│   ├── models.py              # Pydantic models
│   └── middleware.py          # Auth, CORS, logging
│
├── utils/
│   ├── __init__.py
│   ├── text_cleaner.py        # Text preprocessing
│   ├── validators.py          # Input validation
│   └── logger.py              # Logging configuration
│
├── tests/
│   ├── test_document_processor.py
│   ├── test_embeddings.py
│   ├── test_retriever.py
│   ├── test_generator.py
│   └── test_api.py
│
├── data/
│   ├── uploads/               # Uploaded documents
│   ├── processed/             # Processed chunks
│   └── vector_store/          # Vector database files
│
├── notebooks/
│   ├── exploration.ipynb      # Data exploration
│   └── evaluation.ipynb       # Model evaluation
│
└── docs/
    ├── API.md                 # API documentation
    ├── DEPLOYMENT.md          # Deployment guide
    └── CONTRIBUTING.md        # Contribution guidelines
```

## ⚙️ Configuration

### Advanced Settings

Edit `src/config.py` or set environment variables:

```python
# Chunking Strategy
CHUNK_SIZE = 1000              # Tokens per chunk
CHUNK_OVERLAP = 200            # Overlap between chunks
MIN_CHUNK_SIZE = 100           # Minimum viable chunk

# Retrieval
TOP_K = 5                      # Number of chunks to retrieve
SIMILARITY_THRESHOLD = 0.7     # Minimum similarity score

# Generation
MODEL_NAME = "gpt-4"           # LLM model
TEMPERATURE = 0.1              # Response randomness (0-1)
MAX_TOKENS = 500               # Maximum response length

# Caching
ENABLE_CACHE = True
CACHE_TTL = 3600               # Cache timeout (seconds)
```

### Vector Store Options

**FAISS** (Default - Local, Fast)
```python
VECTOR_STORE = "faiss"
FAISS_INDEX_TYPE = "FlatL2"    # or "HNSW" for large datasets
```

**ChromaDB** (Persistent, Production)
```python
VECTOR_STORE = "chromadb"
CHROMA_PERSIST_DIR = "./data/chroma"
CHROMA_COLLECTION = "documents"
```

**Pinecone** (Cloud-hosted, Scalable)
```python
VECTOR_STORE = "pinecone"
PINECONE_API_KEY = "your_key"
PINECONE_ENVIRONMENT = "us-west1-gcp"
PINECONE_INDEX = "doc-qa"
```

## 🧪 Testing

### Run All Tests
```bash
pytest tests/ -v --cov=src
```

### Test Coverage
```bash
pytest --cov=src --cov-report=html
open htmlcov/index.html
```

### Individual Test Suites
```bash
# Document processing
pytest tests/test_document_processor.py

# API endpoints
pytest tests/test_api.py

# End-to-end
pytest tests/test_e2e.py
```

## 🐳 Docker Deployment

### Build and Run
```bash
# Build image
docker build -t doc-qa-agent .

# Run container
docker run -p 8501:8501 -p 8000:8000 \
  -e OPENAI_API_KEY=your_key \
  -v $(pwd)/data:/app/data \
  doc-qa-agent
```

### Docker Compose (Production)
```bash
docker-compose up -d
```

The `docker-compose.yml` includes:
- FastAPI backend
- Streamlit frontend
- Redis cache
- PostgreSQL database
- Nginx reverse proxy

## 📊 Performance

### Benchmarks (on M1 Mac)
- **Document Upload**: ~2s per MB
- **Chunking**: ~500 chunks/second
- **Embedding**: ~100 chunks/second (OpenAI API)
- **Query Response**: ~2-4s end-to-end

### Optimization Tips
1. **Batch Processing**: Process multiple documents simultaneously
2. **Caching**: Enable Redis for repeated queries
3. **Async Operations**: Use `asyncio` for concurrent embedding generation
4. **Index Optimization**: Use HNSW index for >10k documents

## 🔒 Security

- **API Key Management**: Never commit `.env` files
- **Input Sanitization**: Validates all file uploads
- **Rate Limiting**: Prevents API abuse
- **CORS**: Configurable cross-origin policies
- **File Type Validation**: Whitelist of allowed extensions
- **Size Limits**: Maximum 50MB per document

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](docs/CONTRIBUTING.md) for details.

### Development Workflow
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Code Style
- Follow PEP 8 guidelines
- Use `black` for formatting
- Add type hints
- Write docstrings (Google style)

## 🐛 Troubleshooting

### Common Issues

**Problem**: "OpenAI API key not found"
```bash
# Solution: Set environment variable
export OPENAI_API_KEY=your_key_here
```

**Problem**: FAISS installation fails
```bash
# Solution: Use conda
conda install -c conda-forge faiss-cpu
```

**Problem**: Out of memory during embedding
```bash
# Solution: Reduce batch size in config.py
EMBEDDING_BATCH_SIZE = 10  # default: 50
```

**Problem**: Slow query responses
```bash
# Solutions:
# 1. Reduce TOP_K value
# 2. Enable caching
# 3. Use smaller chunk sizes
# 4. Switch to HNSW index
```

## 📚 Documentation

- [API Reference](docs/API.md)
- [Deployment Guide](docs/DEPLOYMENT.md)
- [Architecture Deep Dive](docs/ARCHITECTURE.md)
- [Performance Tuning](docs/PERFORMANCE.md)

## 🗺️ Roadmap

- [ ] Support for images and tables in PDFs
- [ ] Multi-language support
- [ ] Conversational memory (chat history)
- [ ] Fine-tuning on domain-specific data
- [ ] Real-time document updates
- [ ] Advanced analytics dashboard
- [ ] Mobile app interface
- [ ] Voice-to-text queries

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👏 Acknowledgments

- OpenAI for GPT models and embeddings
- LangChain for RAG framework
- FAISS by Facebook Research
- Streamlit for the amazing UI framework

## 📧 Contact

- **Author**: Your Name
- **Email**: your.email@example.com
- **Project Link**: https://github.com/yourusername/document-intelligence-agent
- **Issues**: https://github.com/yourusername/document-intelligence-agent/issues

---

⭐ **Star this repository if you find it helpful!**

Built with ❤️ using Python and AI
