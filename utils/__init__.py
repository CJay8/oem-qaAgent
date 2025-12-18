"""Utility functions for text cleaning and preprocessing"""

import re
import unicodedata
from typing import List


def clean_text(text: str) -> str:
    """
    Clean and normalize text
    
    Args:
        text: Input text
        
    Returns:
        Cleaned text
    """
    # Normalize unicode characters
    text = unicodedata.normalize('NFKD', text)
    
    # Remove non-printable characters
    text = ''.join(char for char in text if char.isprintable() or char in ['\n', '\t'])
    
    # Fix multiple spaces
    text = re.sub(r' +', ' ', text)
    
    # Fix multiple newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Remove leading/trailing whitespace
    text = text.strip()
    
    return text


def remove_urls(text: str) -> str:
    """Remove URLs from text"""
    url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    return re.sub(url_pattern, '', text)


def remove_emails(text: str) -> str:
    """Remove email addresses from text"""
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    return re.sub(email_pattern, '', text)


def normalize_whitespace(text: str) -> str:
    """Normalize all whitespace to single spaces"""
    return ' '.join(text.split())


def remove_special_characters(text: str, keep_punctuation: bool = True) -> str:
    """
    Remove special characters
    
    Args:
        text: Input text
        keep_punctuation: Whether to keep punctuation marks
        
    Returns:
        Cleaned text
    """
    if keep_punctuation:
        # Keep letters, numbers, spaces, and basic punctuation
        pattern = r'[^a-zA-Z0-9\s.,!?;:\-\'"()]'
    else:
        # Keep only letters, numbers, and spaces
        pattern = r'[^a-zA-Z0-9\s]'
    
    return re.sub(pattern, '', text)


def extract_sentences(text: str) -> List[str]:
    """
    Split text into sentences
    
    Args:
        text: Input text
        
    Returns:
        List of sentences
    """
    # Simple sentence splitting (can be improved with NLTK)
    sentence_pattern = r'(?<=[.!?])\s+'
    sentences = re.split(sentence_pattern, text)
    return [s.strip() for s in sentences if s.strip()]


def truncate_text(text: str, max_length: int = 1000, suffix: str = "...") -> str:
    """
    Truncate text to maximum length
    
    Args:
        text: Input text
        max_length: Maximum length
        suffix: Suffix to add if truncated
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    
    return text[:max_length - len(suffix)] + suffix


def remove_code_blocks(text: str) -> str:
    """Remove code blocks from text"""
    # Remove triple backtick code blocks
    text = re.sub(r'```[\s\S]*?```', '', text)
    # Remove inline code
    text = re.sub(r'`[^`]+`', '', text)
    return text


def extract_page_numbers(text: str) -> List[int]:
    """
    Extract page numbers from text markers
    
    Args:
        text: Text containing page markers like [Page 5]
        
    Returns:
        List of page numbers
    """
    page_pattern = r'\[Page (\d+)\]'
    matches = re.findall(page_pattern, text)
    return [int(page) for page in matches]


def remove_page_markers(text: str) -> str:
    """Remove page markers from text"""
    return re.sub(r'\[Page \d+\]\s*', '', text)
