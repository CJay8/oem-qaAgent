"""Tests for embeddings module"""

import pytest
from src.embeddings import EmbeddingGenerator
from unittest.mock import Mock, patch


@pytest.fixture
def mock_openai_response():
    """Mock OpenAI API response"""
    mock_response = Mock()
    mock_response.data = [Mock(embedding=[0.1] * 1536)]
    return mock_response


def test_embedding_generator_initialization():
    """Test embedding generator initialization"""
    with patch('src.embeddings.OpenAI'):
        generator = EmbeddingGenerator(api_key="test_key")
        assert generator.dimension == 1536
        assert generator.model == "text-embedding-ada-002"


def test_cosine_similarity():
    """Test cosine similarity calculation"""
    with patch('src.embeddings.OpenAI'):
        generator = EmbeddingGenerator(api_key="test_key")
        
        # Same vectors should have similarity of 1
        vec1 = [1.0, 0.0, 0.0]
        vec2 = [1.0, 0.0, 0.0]
        similarity = generator.cosine_similarity(vec1, vec2)
        assert abs(similarity - 1.0) < 0.01
        
        # Orthogonal vectors should have similarity of 0
        vec3 = [1.0, 0.0, 0.0]
        vec4 = [0.0, 1.0, 0.0]
        similarity = generator.cosine_similarity(vec3, vec4)
        assert abs(similarity) < 0.01


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
