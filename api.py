#!/usr/bin/env python3
"""
Dialogue Chatbot REST API with Swagger/OpenAPI Documentation
NO authentication needed - Just send requests and get responses
"""

from flask import Flask, request, jsonify, redirect
from flask_cors import CORS
from flasgger import Swagger
import os
import sys
import pickle
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import chatbot classes as fallback
from chatbots import HybridChatbot, RetrievalChatbot, RuleBasedChatbot

# Initialize Flask
app = Flask(__name__)
CORS(app)

# Initialize Swagger
swagger = Swagger(app, template={
    "swagger": "2.0",
    "info": {
        "title": "Dialogue Chatbot API",
        "description": "Dialogue Chatbot REST API - NO AUTHENTICATION NEEDED",
        "version": "1.0.0"
    },
    "host": "localhost:5000",
    "basePath": "/api",
    "schemes": ["http"]
})

# Load trained models from pickle files
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

models = {}
model_status = {}

def load_trained_models():
    """Load trained models from pickle files"""
    model_files = {
        'hybrid': 'hybrid_chatbot.pkl',
        'retrieval': 'retrieval_chatbot.pkl',
        'rule_based': 'rule_based_chatbot.pkl'
    }
    
    for model_name, filename in model_files.items():
        model_path = os.path.join(MODELS_DIR, filename)
        
        if os.path.exists(model_path):
            try:
                with open(model_path, 'rb') as f:
                    models[model_name] = pickle.load(f)
                model_status[model_name] = f'✓ Loaded from {filename}'
                print(f"  ✓ Loaded {model_name} from {filename}")
            except Exception as e:
                print(f"  ⚠ Failed to load {model_name}: {str(e)}")
                print(f"    Using default instance instead")
                models[model_name] = get_default_model(model_name)
                model_status[model_name] = f'Using default (load failed: {str(e)[:50]})'
        else:
            print(f"  ⚠ Model file not found: {filename}")
            print(f"    Using default instance instead")
            models[model_name] = get_default_model(model_name)
            model_status[model_name] = 'Using default (file not found)'

def get_default_model(model_name):
    """Get default model instance as fallback"""
    if model_name == 'hybrid':
        return HybridChatbot()
    elif model_name == 'retrieval':
        return RetrievalChatbot()
    elif model_name == 'rule_based':
        return RuleBasedChatbot()
    return HybridChatbot()

# Load models at startup
load_trained_models()

# Chat history storage (in-memory)
chat_history = []

print("\n" + "="*70)
print("🚀 DIALOGUE CHATBOT API - STARTED")
print("="*70)
print("\n📍 Server: http://localhost:5000")
print("📖 Swagger Docs: http://localhost:5000/apidocs")
print("\n📊 Models Status:")
for model_name, status in model_status.items():
    print(f"  {model_name}: {status}")
print("\n🌐 Main Endpoints:")
print("  POST /api/chat                - Send message (generic)")
print("  POST /api/chat/{model}        - Send message to specific model")
print("  GET  /api/models              - List available models")
print("  GET  /api/chat-list           - Get chat history")
print("  GET  /api/health              - Health check")
print("\n💻 Quick Example:")
print("  curl -X POST http://localhost:5000/api/chat \\")
print("    -H 'Content-Type: application/json' \\")
print("    -d '{\"text\": \"Hello\", \"model\": \"hybrid\"}'")
print("\n" + "="*70 + "\n")




@app.route('/', methods=['GET'])
def index():
    """Redirect to Swagger UI"""
    return redirect('/apidocs')


@app.route('/api', methods=['GET'])
def api_info():
    """API info endpoint"""
    return jsonify({
        'status': 'running',
        'name': 'Dialogue Chatbot API',
        'version': '1.0.0',
        'message': 'NO AUTHENTICATION REQUIRED',
        'documentation': 'Visit http://localhost:5000/apidocs for Swagger UI',
        'endpoints': {
            'POST /api/chat': 'Send message to chatbot',
            'POST /api/chat/{model}': 'Send message to specific model',
            'GET /api/models': 'List available models',
            'GET /api/health': 'Health check'
        }
    }), 200




@app.route('/api/health', methods=['GET'])
def health():
    """
    Health check endpoint
    ---
    tags:
      - Health
    responses:
      200:
        description: API is healthy
        schema:
          properties:
            status:
              type: string
              example: "healthy"
            timestamp:
              type: string
              example: "2024-01-15T10:30:45.123456"
    """
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat()
    }), 200




@app.route('/api/models', methods=['GET'])
def get_models():
    """
    Get list of available models
    ---
    tags:
      - Models
    responses:
      200:
        description: List of available models
        schema:
          properties:
            available_models:
              type: array
              items:
                type: string
              example: ["hybrid", "retrieval", "rule_based"]
            models:
              type: object
              example:
                hybrid: "Best for general conversations"
                retrieval: "Best for similarity matching"
                rule_based: "Best for pattern matching"
    """
    return jsonify({
        'available_models': list(models.keys()),
        'models': {
            'hybrid': 'Best for general conversations - combines rule-based and retrieval',
            'retrieval': 'Best for similarity matching - uses TF-IDF',
            'rule_based': 'Best for pattern matching - uses predefined rules'
        }
    }), 200




@app.route('/api/chat-history', methods=['GET'])
def get_chat_history():
    """
    Get chat history
    ---
    tags:
      - Chat
    parameters:
      - name: limit
        in: query
        type: integer
        default: 50
        description: "Maximum number of chat messages to return"
      - name: model
        in: query
        type: string
        description: "Filter by model name (optional)"
    responses:
      200:
        description: Chat history
        schema:
          properties:
            total:
              type: integer
              example: 5
            messages:
              type: array
              items:
                type: object
                properties:
                  id:
                    type: integer
                  input:
                    type: string
                  response:
                    type: string
                  model:
                    type: string
                  timestamp:
                    type: string
    """
    limit = request.args.get('limit', 50, type=int)
    model_filter = request.args.get('model', None, type=str)
    
    # Filter chat history
    filtered_history = chat_history
    if model_filter:
        filtered_history = [h for h in chat_history if h['model'] == model_filter]
    
    # Limit results
    filtered_history = filtered_history[-limit:]
    
    return jsonify({
        'total': len(filtered_history),
        'limit': limit,
        'model_filter': model_filter,
        'messages': filtered_history
    }), 200


@app.route('/api/chat-history/clear', methods=['DELETE'])
def clear_chat_history():
    """
    Clear all chat history
    ---
    tags:
      - Chat
    responses:
      200:
        description: Chat history cleared
        schema:
          properties:
            message:
              type: string
              example: "Chat history cleared"
            cleared_count:
              type: integer
    """
    global chat_history
    cleared_count = len(chat_history)
    chat_history = []
    
    return jsonify({
        'message': 'Chat history cleared',
        'cleared_count': cleared_count
    }), 200




@app.route('/api/chat', methods=['POST'])
def chat():
    """
    Send a message to the chatbot
    ---
    tags:
      - Chat
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          required:
            - text
          properties:
            text:
              type: string
              example: "Hello"
              description: "User message (max 500 characters)"
            model:
              type: string
              enum: ["hybrid", "retrieval", "rule_based"]
              example: "hybrid"
              description: "Model to use (optional, defaults to hybrid)"
    responses:
      200:
        description: Successful response
        schema:
          properties:
            input:
              type: string
              example: "Hello"
            response:
              type: string
              example: "Hello! How can I help you?"
            model:
              type: string
              example: "hybrid"
            timestamp:
              type: string
              example: "2024-01-15T10:30:45.123456"
      400:
        description: Invalid request
      404:
        description: Model not found
      500:
        description: Server error
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        
        text = data.get('text', '').strip()
        model_name = data.get('model', 'hybrid').lower()
        
        # Validate input
        if not text:
            return jsonify({'error': 'text field is required and cannot be empty'}), 400
        
        if len(text) > 500:
            return jsonify({'error': 'text too long (max 500 characters)'}), 400
        
        # Check if model exists
        if model_name not in models:
            return jsonify({
                'error': f'Unknown model: {model_name}',
                'available_models': list(models.keys())
            }), 404
        
        # Get response from model
        model = models[model_name]
        response = model.get_response(text)
        
        # Save to history
        chat_entry = {
            'id': len(chat_history) + 1,
            'input': text,
            'response': response,
            'model': model_name,
            'timestamp': datetime.now().isoformat()
        }
        chat_history.append(chat_entry)
        
        return jsonify(chat_entry), 200
    
    except Exception as e:
        return jsonify({
            'error': 'Server error',
            'details': str(e)
        }), 500


@app.route('/api/chat/<model_name>', methods=['POST'])
def chat_with_model(model_name):
    """
    Send a message to a specific model
    ---
    tags:
      - Chat
    parameters:
      - name: model_name
        in: path
        required: true
        type: string
        enum: ["hybrid", "retrieval", "rule_based"]
        description: "Model name (hybrid, retrieval, or rule_based)"
      - name: body
        in: body
        required: true
        schema:
          type: object
          required:
            - text
          properties:
            text:
              type: string
              example: "Hello"
              description: "User message (max 500 characters)"
    responses:
      200:
        description: Successful response
        schema:
          properties:
            input:
              type: string
            response:
              type: string
            model:
              type: string
            timestamp:
              type: string
      400:
        description: Invalid request
      404:
        description: Model not found
      500:
        description: Server error
    """
    try:
        data = request.get_json() or {}
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({'error': 'text field is required'}), 400
        
        if model_name not in models:
            return jsonify({'error': f'Unknown model: {model_name}'}), 404
        
        model = models[model_name]
        response = model.get_response(text)
        
        # Save to history
        chat_entry = {
            'id': len(chat_history) + 1,
            'input': text,
            'response': response,
            'model': model_name,
            'timestamp': datetime.now().isoformat()
        }
        chat_history.append(chat_entry)
        
        return jsonify(chat_entry), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    """404 error handler"""
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(405)
def method_not_allowed(error):
    """405 error handler"""
    return jsonify({'error': 'Method not allowed'}), 405


@app.errorhandler(500)
def internal_error(error):
    """500 error handler"""
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    # Run on all interfaces, port 5000
    app.run(host='0.0.0.0', port=5000, debug=False)
