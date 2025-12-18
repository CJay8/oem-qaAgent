#!/bin/bash

# Quick Start Script for Document Intelligence Q&A Agent

echo "🚀 Starting Document Intelligence Q&A Agent"
echo "==========================================="

# Check if .env exists
if [ ! -f .env ]; then
    echo "⚠️  .env file not found. Creating from template..."
    cp .env.example .env
    echo "✅ Created .env file. Please edit it and add your OPENAI_API_KEY"
    echo ""
    echo "To edit: nano .env"
    echo "Then run this script again."
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install requirements
echo "📥 Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

# Create data directories
echo "📁 Setting up data directories..."
mkdir -p data/uploads data/processed data/vector_store logs

echo ""
echo "✅ Setup complete!"
echo ""
echo "Choose how to run the application:"
echo ""
echo "1️⃣  Streamlit Web Interface:"
echo "   streamlit run app.py"
echo ""
echo "2️⃣  FastAPI Backend:"
echo "   uvicorn api.main:app --reload"
echo ""
echo "3️⃣  Both (in separate terminals):"
echo "   Terminal 1: streamlit run app.py"
echo "   Terminal 2: uvicorn api.main:app --reload"
echo ""
echo "4️⃣  Docker:"
echo "   docker-compose up"
echo ""

# Ask user what to run
read -p "Enter choice (1-4) or press Enter to exit: " choice

case $choice in
    1)
        echo "🌐 Starting Streamlit..."
        streamlit run app.py
        ;;
    2)
        echo "🔌 Starting FastAPI..."
        uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
        ;;
    3)
        echo "Starting both services..."
        echo "Note: FastAPI will run in background"
        uvicorn api.main:app --host 0.0.0.0 --port 8000 &
        streamlit run app.py
        ;;
    4)
        echo "🐳 Starting with Docker..."
        docker-compose up
        ;;
    *)
        echo "Exiting. Run commands manually when ready!"
        ;;
esac
