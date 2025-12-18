"""Tests for document processor"""

import pytest
from pathlib import Path
import tempfile
from src.document_processor import DocumentProcessor, validate_file


@pytest.fixture
def processor():
    """Create document processor instance"""
    return DocumentProcessor()


@pytest.fixture
def sample_text_file():
    """Create a sample text file"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write("This is a test document.\n")
        f.write("It contains multiple lines.\n")
        f.write("We will test the document processor with this file.")
        return f.name


def test_processor_initialization(processor):
    """Test processor initialization"""
    assert processor.chunk_size > 0
    assert processor.chunk_overlap >= 0
    assert processor.text_splitter is not None


def test_extract_from_text(processor, sample_text_file):
    """Test text extraction from text file"""
    file_path = Path(sample_text_file)
    text, metadata = processor._extract_from_text(file_path, {})
    
    assert len(text) > 0
    assert "test document" in text
    assert "line_count" in metadata
    
    # Cleanup
    file_path.unlink()


def test_clean_text(processor):
    """Test text cleaning"""
    dirty_text = "This   has    multiple   spaces\n\n\n\nand newlines"
    clean = processor._clean_text(dirty_text)
    
    assert "  " not in clean
    assert "\n\n\n" not in clean


def test_count_tokens(processor):
    """Test token counting"""
    text = "This is a test sentence with multiple words."
    count = processor._count_tokens(text)
    
    assert count > 0
    assert isinstance(count, int)


def test_generate_document_id(processor):
    """Test document ID generation"""
    file_path = Path("test.txt")
    doc_id = processor._generate_document_id(file_path)
    
    assert doc_id.startswith("doc_")
    assert len(doc_id) > 4


def test_validate_file():
    """Test file validation"""
    # This will fail as file doesn't exist
    result = validate_file("nonexistent.pdf")
    assert result is False


def test_process_document(processor, sample_text_file):
    """Test full document processing"""
    result = processor.process_document(sample_text_file)
    
    assert "document_id" in result
    assert "chunks" in result
    assert "filename" in result
    assert len(result["chunks"]) > 0
    
    # Cleanup
    Path(sample_text_file).unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
