# Sample Documents for Document Intelligence Q&A Agent

This directory contains sample documents you can use to test the Document Intelligence Q&A Agent.

## 📄 Available Sample Documents

### 1. **artificial_intelligence.md**
- **Format**: Markdown
- **Topic**: Artificial Intelligence overview, applications, challenges, and future
- **Content**: Comprehensive guide covering AI types, technologies (ML, Deep Learning, NLP), applications across industries, ethical considerations, and future trends
- **Best for testing**: Multi-section documents, technical content, future predictions

**Sample Questions:**
- What is the difference between narrow AI and general AI?
- What are the main applications of AI in healthcare?
- What are the ethical concerns around AI?
- What predictions are made for AI by 2035?

---

### 2. **climate_change.txt**
- **Format**: Plain Text
- **Topic**: Climate change causes, impacts, and solutions
- **Content**: Detailed overview of greenhouse gases, climate impacts, mitigation strategies, and the Paris Agreement
- **Best for testing**: Long-form text, scientific content, statistics, policy information

**Sample Questions:**
- What are the main causes of climate change?
- How much has global temperature increased since pre-industrial times?
- What solutions exist for reducing carbon emissions?
- What is the Paris Agreement?
- How does climate change affect ocean ecosystems?

---

### 3. **project_management.md**
- **Format**: Markdown
- **Topic**: Digital transformation project documentation
- **Content**: Complete project plan including objectives, phases, budget, risks, KPIs, and lessons learned
- **Best for testing**: Structured business documents, tables, project data, multiple stakeholders

**Sample Questions:**
- What is the budget for Project Phoenix?
- What are the main risks identified in the project?
- Which phase is currently in progress?
- What applications have been migrated so far?
- What are the expected cost savings?
- Who is the project manager?

---

### 4. **healthy_living.txt**
- **Format**: Plain Text
- **Topic**: Comprehensive health and wellness guide
- **Content**: Nutrition, exercise, sleep, mental health, and daily habits for healthy living
- **Best for testing**: Instructional content, lists, recommendations, wellness advice

**Sample Questions:**
- What are the three main macronutrients?
- How much water should I drink daily?
- What are the benefits of regular exercise?
- What is a good weekly exercise plan?
- How many hours of sleep do adults need?
- What are some stress management techniques?

---

## 🚀 Quick Test Guide

### Using the Streamlit Web Interface

1. **Start the application:**
   ```bash
   streamlit run app.py
   ```

2. **Upload documents:**
   - Click "Upload Documents" in the sidebar
   - Select one or more sample documents from this folder
   - Click "Process Documents"

3. **Ask questions:**
   - Type a question in the text area
   - Click "Get Answer"
   - Review the AI-generated response and source citations

### Using the FastAPI

1. **Start the API:**
   ```bash
   uvicorn api.main:app --reload
   ```

2. **Upload a document:**
   ```bash
   curl -X POST "http://localhost:8000/upload" \
     -F "file=@samples/artificial_intelligence.md"
   ```

3. **Query the document:**
   ```bash
   curl -X POST "http://localhost:8000/query" \
     -H "Content-Type: application/json" \
     -d '{
       "question": "What is Machine Learning?",
       "top_k": 5,
       "include_sources": true
     }'
   ```

### Using Python Code

```python
from src.rag_pipeline import RAGPipeline

# Initialize pipeline
pipeline = RAGPipeline()

# Add document
result = pipeline.add_document("samples/artificial_intelligence.md")
print(f"Processed: {result['filename']} ({result['chunks']} chunks)")

# Query
response = pipeline.query(
    question="What are the main types of AI?",
    top_k=5,
    include_sources=True
)

print(f"Answer: {response['answer']}")
print(f"Confidence: {response['confidence']:.2%}")
print(f"Sources: {len(response['sources'])}")
```

## 💡 Testing Tips

### Test Different Question Types

1. **Factual Questions:**
   - "What is X?"
   - "Who is responsible for Y?"
   - "When was Z?"

2. **Comparative Questions:**
   - "What is the difference between A and B?"
   - "Compare X and Y"

3. **Listing Questions:**
   - "What are the main benefits of X?"
   - "List the challenges of Y"

4. **Explanatory Questions:**
   - "How does X work?"
   - "Explain the process of Y"

5. **Opinion/Summary Questions:**
   - "What are the recommendations?"
   - "Summarize the main points"

### Test Multiple Documents

Upload all sample documents and ask questions that span multiple topics:
- "What documents discuss environmental issues?"
- "Which document talks about digital technology?"

### Test Edge Cases

- Ask questions not covered in the documents
- Ask very specific questions
- Ask very broad questions
- Use different phrasings of the same question

## 📊 Expected Performance

- **Processing Time**: 2-5 seconds per document
- **Query Response**: 2-4 seconds
- **Confidence Scores**: Should be 0.6-0.9 for well-covered topics
- **Source Citations**: Should provide 3-5 relevant chunks

## 🎯 What to Look For

✅ **Good Results:**
- Accurate answers based on document content
- Relevant source citations
- High confidence scores (>0.7) for covered topics
- Clear indication when information isn't in documents

❌ **Areas to Improve:**
- Low confidence scores may indicate need for better chunking
- Irrelevant sources suggest similarity threshold adjustment
- Slow responses may need caching or optimization

## 🔄 Creating Your Own Test Documents

You can add your own documents to test:

1. **Supported Formats:**
   - PDF (.pdf)
   - Microsoft Word (.docx)
   - Plain Text (.txt)
   - Markdown (.md)

2. **Best Practices:**
   - Keep documents under 50MB
   - Use clear section headings
   - Include specific facts and data
   - Organize content logically

3. **Save to samples folder:**
   ```bash
   cp your-document.pdf samples/
   ```

## 📝 Document Statistics

| Document | Format | Size | Estimated Chunks | Topic Coverage |
|----------|--------|------|------------------|----------------|
| artificial_intelligence.md | Markdown | ~15KB | 12-15 | Technology/AI |
| climate_change.txt | Text | ~18KB | 15-18 | Environment/Science |
| project_management.md | Markdown | ~14KB | 10-13 | Business/PM |
| healthy_living.txt | Text | ~17KB | 14-17 | Health/Wellness |

---

**Note**: These sample documents are for testing purposes. The AI will only answer based on the content of these documents. For production use, upload your own domain-specific documents.

Happy testing! 🚀
