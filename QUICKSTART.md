# Document Intelligence Q&A Agent - Quick Start Guide

## 🎯 First Time Setup

### 1. Install Python Dependencies
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Run the Application

**Option A: Streamlit Interface**
```bash
streamlit run app.py
```
Open http://localhost:8501

**Option B: FastAPI Backend**
```bash
uvicorn api.main:app --reload
```
API docs at http://localhost:8000/docs

**Option C: Quick Start Script**
```bash
chmod +x start.sh
./start.sh
```

## 📝 Example Usage

### Using the Web Interface
1. Upload a PDF/DOCX/TXT file
2. Click "Process Documents"
3. Ask a question about your document
4. Get AI-generated answers with source citations

### Using the API
```bash
# Upload document
curl -X POST "http://localhost:8000/upload" \
  -F "file=@document.pdf"

# Query
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main points?"}'
```

## 🐛 Troubleshooting

**OpenAI API Key Error**
- Make sure `.env` file exists
- Verify OPENAI_API_KEY is set correctly

**Module Not Found**
```bash
pip install -r requirements.txt
```

**Port Already in Use**
```bash
# Change port in .env or use:
streamlit run app.py --server.port 8502
uvicorn api.main:app --port 8001
```

## 📚 Next Steps
- Read the full [README.md](README.md)
- Check [API documentation](http://localhost:8000/docs)
- Run tests: `pytest tests/ -v`
