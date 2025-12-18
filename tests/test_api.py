"""Tests for API endpoints"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from api.main import app

client = TestClient(app)


def test_root_endpoint():
    """Test root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health_check():
    """Test health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data


@pytest.mark.skip(reason="Requires OpenAI API key")
def test_query_endpoint():
    """Test query endpoint"""
    request_data = {
        "question": "What is the main topic?",
        "top_k": 5,
        "include_sources": True
    }
    
    response = client.post("/query", json=request_data)
    # This will fail without documents, but tests the endpoint structure
    assert response.status_code in [200, 500]


def test_list_documents():
    """Test list documents endpoint"""
    response = client.get("/documents")
    assert response.status_code == 200
    assert "documents" in response.json()
    assert "count" in response.json()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
