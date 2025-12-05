#!/bin/bash
# Quick setup and run script for Dialogue Chatbot API & Dashboard

echo "========================================"
echo "🚀 Dialogue Chatbot API Setup"
echo "========================================"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed"
    exit 1
fi

echo "✓ Python 3 found"
echo ""

# Install requirements
echo "📦 Installing dependencies..."
pip install -r requirements.txt -q

if [ $? -ne 0 ]; then
    echo "❌ Failed to install requirements"
    exit 1
fi

echo "✓ Dependencies installed"
echo ""

# Create visualizations
echo "🎨 Generating project visualizations..."
python3 dashboard.py

if [ $? -ne 0 ]; then
    echo "⚠️  Warning: Dashboard generation had issues"
fi

echo ""
echo "========================================"
echo "✅ Setup Complete!"
echo "========================================"
echo ""
echo "🌐 To start the API server, run:"
echo "   python3 api.py"
echo ""
echo "   Then open: http://localhost:5000"
echo ""
echo "📖 API Documentation:"
echo "   http://localhost:5000/api/docs"
echo ""
echo "========================================"
