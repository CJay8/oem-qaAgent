"""Document processing module for parsing and chunking documents"""

import os
from pathlib import Path
from typing import List, Dict, Any
import hashlib
from datetime import datetime

# PDF Processing
import PyPDF2
import pdfplumber

# DOCX Processing
from docx import Document as DocxDocument

# Text Processing
from langchain_text_splitters import RecursiveCharacterTextSplitter
from bs4 import BeautifulSoup
import tiktoken

from .config import settings


class DocumentProcessor:
    """Handles document parsing, cleaning, and chunking"""
    
    def __init__(self):
        self.chunk_size = settings.chunk_size
        self.chunk_overlap = settings.chunk_overlap
        self.min_chunk_size = settings.min_chunk_size
        self.encoding = tiktoken.get_encoding("cl100k_base")
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=self._count_tokens,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
    
    def process_document(self, file_path: str) -> Dict[str, Any]:
        """
        Process a document: extract text, chunk, and prepare metadata
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Dictionary containing document metadata and chunks
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Generate document ID
        doc_id = self._generate_document_id(file_path)
        
        # Extract text based on file type
        text, metadata = self._extract_text(file_path)
        
        # Clean text
        cleaned_text = self._clean_text(text)
        
        # Create chunks
        chunks = self._create_chunks(cleaned_text, doc_id, metadata)
        
        return {
            "document_id": doc_id,
            "filename": file_path.name,
            "file_type": file_path.suffix.lower(),
            "text": cleaned_text,
            "chunks": chunks,
            "metadata": metadata,
            "processed_at": datetime.utcnow().isoformat(),
            "chunk_count": len(chunks)
        }
    
    def _extract_text(self, file_path: Path) -> tuple[str, Dict[str, Any]]:
        """Extract text from document based on file type"""
        extension = file_path.suffix.lower()
        metadata = {
            "filename": file_path.name,
            "file_size": file_path.stat().st_size,
            "file_type": extension
        }
        
        if extension == ".pdf":
            return self._extract_from_pdf(file_path, metadata)
        elif extension == ".docx":
            return self._extract_from_docx(file_path, metadata)
        elif extension in [".txt", ".md"]:
            return self._extract_from_text(file_path, metadata)
        else:
            raise ValueError(f"Unsupported file type: {extension}")
    
    def _extract_from_pdf(self, file_path: Path, metadata: Dict) -> tuple[str, Dict]:
        """Extract text from PDF using pdfplumber"""
        text_content = []
        
        with pdfplumber.open(file_path) as pdf:
            metadata["page_count"] = len(pdf.pages)
            
            for page_num, page in enumerate(pdf.pages, 1):
                page_text = page.extract_text()
                if page_text:
                    text_content.append(f"[Page {page_num}]\n{page_text}")
        
        return "\n\n".join(text_content), metadata
    
    def _extract_from_docx(self, file_path: Path, metadata: Dict) -> tuple[str, Dict]:
        """Extract text from DOCX file"""
        doc = DocxDocument(file_path)
        
        text_content = []
        for para in doc.paragraphs:
            if para.text.strip():
                text_content.append(para.text)
        
        metadata["paragraph_count"] = len(text_content)
        
        return "\n\n".join(text_content), metadata
    
    def _extract_from_text(self, file_path: Path, metadata: Dict) -> tuple[str, Dict]:
        """Extract text from plain text or markdown file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        metadata["line_count"] = text.count('\n') + 1
        
        return text, metadata
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove excessive whitespace
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(line for line in lines if line)
        
        # Remove control characters
        text = ''.join(char for char in text if char.isprintable() or char in ['\n', '\t'])
        
        # Normalize spaces
        text = ' '.join(text.split())
        
        return text
    
    def _create_chunks(
        self, 
        text: str, 
        doc_id: str, 
        metadata: Dict
    ) -> List[Dict[str, Any]]:
        """Split text into overlapping chunks"""
        # Split text
        text_chunks = self.text_splitter.split_text(text)
        
        # Create chunk objects with metadata
        chunks = []
        for idx, chunk_text in enumerate(text_chunks):
            if len(chunk_text.strip()) < self.min_chunk_size:
                continue
            
            chunk = {
                "chunk_id": f"{doc_id}_chunk_{idx}",
                "document_id": doc_id,
                "text": chunk_text,
                "chunk_index": idx,
                "token_count": self._count_tokens(chunk_text),
                "metadata": {
                    **metadata,
                    "chunk_index": idx,
                    "total_chunks": len(text_chunks)
                }
            }
            chunks.append(chunk)
        
        return chunks
    
    def _count_tokens(self, text: str) -> int:
        """Count tokens in text using tiktoken"""
        return len(self.encoding.encode(text))
    
    def _generate_document_id(self, file_path: Path) -> str:
        """Generate unique document ID based on filename and timestamp"""
        timestamp = datetime.utcnow().isoformat()
        hash_input = f"{file_path.name}_{timestamp}"
        return f"doc_{hashlib.md5(hash_input.encode()).hexdigest()[:12]}"


def validate_file(file_path: str) -> bool:
    """Validate file type and size"""
    file_path = Path(file_path)
    
    # Check if file exists
    if not file_path.exists():
        return False
    
    # Check file extension
    if file_path.suffix.lower()[1:] not in settings.get_allowed_extensions():
        return False
    
    # Check file size
    if file_path.stat().st_size > settings.max_document_size:
        return False
    
    return True
