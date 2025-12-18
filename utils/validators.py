"""Input validation utilities"""

from pathlib import Path
from typing import List, Optional
import mimetypes


def validate_file_extension(filename: str, allowed_extensions: List[str]) -> bool:
    """
    Validate file extension
    
    Args:
        filename: File name
        allowed_extensions: List of allowed extensions (without dot)
        
    Returns:
        True if valid, False otherwise
    """
    extension = Path(filename).suffix.lower()[1:]  # Remove the dot
    return extension in allowed_extensions


def validate_file_size(file_path: str, max_size: int) -> bool:
    """
    Validate file size
    
    Args:
        file_path: Path to file
        max_size: Maximum size in bytes
        
    Returns:
        True if valid, False otherwise
    """
    try:
        size = Path(file_path).stat().st_size
        return size <= max_size
    except Exception:
        return False


def validate_mime_type(file_path: str, allowed_mimes: Optional[List[str]] = None) -> bool:
    """
    Validate MIME type
    
    Args:
        file_path: Path to file
        allowed_mimes: List of allowed MIME types
        
    Returns:
        True if valid, False otherwise
    """
    if allowed_mimes is None:
        allowed_mimes = [
            'application/pdf',
            'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            'text/plain',
            'text/markdown'
        ]
    
    mime_type, _ = mimetypes.guess_type(file_path)
    return mime_type in allowed_mimes


def validate_question(question: str, min_length: int = 3, max_length: int = 1000) -> bool:
    """
    Validate question text
    
    Args:
        question: Question text
        min_length: Minimum length
        max_length: Maximum length
        
    Returns:
        True if valid, False otherwise
    """
    if not question or not question.strip():
        return False
    
    length = len(question.strip())
    return min_length <= length <= max_length


def sanitize_filename(filename: str) -> str:
    """
    Sanitize filename to prevent path traversal
    
    Args:
        filename: Original filename
        
    Returns:
        Sanitized filename
    """
    # Get just the filename without path
    filename = Path(filename).name
    
    # Remove or replace dangerous characters
    dangerous_chars = ['/', '\\', '..', '\0']
    for char in dangerous_chars:
        filename = filename.replace(char, '_')
    
    return filename
