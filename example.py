"""
Example usage script for Document Intelligence Q&A Agent

This script demonstrates how to use the RAG pipeline programmatically.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.rag_pipeline import RAGPipeline
import os

def main():
    """Demo the Document Q&A system"""
    
    print("=" * 60)
    print("📚 Document Intelligence Q&A Agent - Example")
    print("=" * 60)
    print()
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  Error: OPENAI_API_KEY not found in environment")
        print("Please set it in your .env file or export it:")
        print("export OPENAI_API_KEY='your-key-here'")
        return
    
    # Initialize pipeline
    print("🔧 Initializing RAG Pipeline...")
    pipeline = RAGPipeline()
    print("✅ Pipeline initialized")
    print()
    
    # Example: Add a document
    print("📄 Example 1: Adding a Document")
    print("-" * 60)
    
    # Create a sample document
    sample_doc_path = Path("sample_document.txt")
    sample_content = """
    Artificial Intelligence and Machine Learning
    
    Artificial Intelligence (AI) is transforming how we interact with technology.
    Machine Learning, a subset of AI, enables computers to learn from data without
    being explicitly programmed.
    
    Key applications include:
    1. Natural Language Processing - Understanding human language
    2. Computer Vision - Analyzing images and videos
    3. Predictive Analytics - Forecasting future trends
    4. Robotics - Autonomous systems and automation
    
    The future of AI holds tremendous potential for solving complex problems
    in healthcare, education, climate change, and many other fields.
    """
    
    # Write sample document
    sample_doc_path.write_text(sample_content)
    print(f"📝 Created sample document: {sample_doc_path}")
    
    try:
        # Add document to pipeline
        result = pipeline.add_document(str(sample_doc_path))
        print(f"✅ Document added successfully!")
        print(f"   - Document ID: {result['document_id']}")
        print(f"   - Chunks created: {result['chunks']}")
        print(f"   - Processing time: {result['processing_time']}s")
        print()
        
        # Example: Query the document
        print("💬 Example 2: Querying the Document")
        print("-" * 60)
        
        questions = [
            "What is Machine Learning?",
            "What are the main applications of AI?",
            "What does the document say about the future of AI?"
        ]
        
        for i, question in enumerate(questions, 1):
            print(f"\n❓ Question {i}: {question}")
            
            response = pipeline.query(
                question=question,
                top_k=3,
                include_sources=True
            )
            
            print(f"\n💡 Answer:")
            print(f"   {response['answer']}")
            print(f"\n📊 Metadata:")
            print(f"   - Confidence: {response['confidence']*100:.1f}%")
            print(f"   - Processing time: {response['processing_time']}s")
            print(f"   - Tokens used: {response['tokens_used']}")
            print(f"   - Sources found: {len(response['sources'])}")
            
            if response['sources']:
                print(f"\n📚 Top Source:")
                top_source = response['sources'][0]
                print(f"   - Relevance: {top_source['similarity_score']*100:.1f}%")
                print(f"   - Text: {top_source['text'][:100]}...")
        
        print()
        print("=" * 60)
        
        # Example: List all documents
        print("\n📋 Example 3: Listing Documents")
        print("-" * 60)
        documents = pipeline.list_documents()
        print(f"Total documents: {len(documents)}")
        for doc in documents:
            print(f"  - {doc['filename']} ({doc['chunk_count']} chunks)")
        
        print()
        print("✅ Demo completed successfully!")
        print()
        print("🚀 Next Steps:")
        print("  1. Run the web interface: streamlit run app.py")
        print("  2. Try the API: uvicorn api.main:app --reload")
        print("  3. Upload your own documents and ask questions!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nMake sure you have:")
        print("  1. Set OPENAI_API_KEY in .env")
        print("  2. Installed all dependencies: pip install -r requirements.txt")
    
    finally:
        # Clean up sample document
        if sample_doc_path.exists():
            sample_doc_path.unlink()
            print(f"\n🧹 Cleaned up sample document")


if __name__ == "__main__":
    main()
