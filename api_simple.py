#!/usr/bin/env python3
"""
Dialogue Chatbot REST API
Uses trained models from pickle files - NO static data
"""

from flask import Flask, request, jsonify, redirect
from flask_cors import CORS
from flasgger import Swagger
import os
import sys
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import chatbot classes FIRST so pickle can find them
from chatbots import HybridChatbot, RetrievalChatbot, RuleBasedChatbot

# Import data loader
from data_loader import get_all_models

# Initialize Flask
app = Flask(__name__)
CORS(app)

# Initialize Swagger
swagger = Swagger(app, template={
    "swagger": "2.0",
    "info": {
        "title": "Dialogue Chatbot API",
        "description": "REST API for dialogue chatbot using trained machine learning models. Uses semantic matching on 2,980 training dialogue pairs.",
        "version": "1.0.0",
        "contact": {
            "name": "Dialogue Project"
        }
    },
    "host": "localhost:5000",
    "basePath": "/api",
    "schemes": ["http"],
    "consumes": ["application/json"],
    "produces": ["application/json"]
})

# Load trained models
loaded_models = get_all_models()
models = {name: data['model'] for name, data in loaded_models.items() if data['model'] is not None}

# Chat history storage
chat_history = []

print("\n" + "="*70)
print("🚀 DIALOGUE CHATBOT API - USING TRAINED MODELS")
print("="*70)
print("\n📍 Server: http://localhost:5000")
print("📖 Swagger Docs: http://localhost:5000/apidocs")
print("\n📊 Loaded Models:")
for model_name, data in loaded_models.items():
    status = "✓" if data['status'] == 'loaded' else "✗"
    print(f"  {status} {model_name}: {data['status']}")

print("\n🌐 Endpoints:")
print("  POST /api/chat                - Send message")
print("  POST /api/chat/{model}        - Send to specific model")
print("  GET  /api/models              - List models")
print("  GET  /api/chat-list           - Chat history")
print("  DELETE /api/chat-list         - Clear history")
print("  GET  /api/health              - Health check")
print("\n" + "="*70 + "\n")


@app.route('/', methods=['GET'])
def index():
    """Redirect to Swagger docs"""
    return redirect('/apidocs')


@app.route('/api/health', methods=['GET'])
def health():
    """
    Health check
    ---
    tags:
      - Health
    responses:
      200:
        description: API status
    """
    return jsonify({
        'status': 'healthy',
        'models_loaded': len(models),
        'total_models': 3,
        'timestamp': datetime.now().isoformat()
    }), 200


@app.route('/api/models', methods=['GET'])
def get_models_list():
    """
    Get list of available chatbot models
    ---
    tags:
      - Models
    responses:
      200:
        description: List of available models and their status
        schema:
          type: object
          properties:
            available_models:
              type: array
              items:
                type: string
              example: ["hybrid", "retrieval", "rule_based"]
            total:
              type: integer
              example: 3
            model_details:
              type: object
              description: Status of each model
    """
    return jsonify({
        'available_models': list(models.keys()),
        'total': len(models),
        'model_details': {name: data['status'] for name, data in loaded_models.items()}
    }), 200


@app.route('/api/chat', methods=['POST'])
def chat():
    """
    Send message to chatbot and get response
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
              description: User message (max 500 characters)
              example: "hello"
            model:
              type: string
              description: Model name (hybrid, retrieval, or rule_based). Defaults to 'hybrid'
              example: "hybrid"
    responses:
      200:
        description: Successful response with chatbot reply
        schema:
          type: object
          properties:
            id:
              type: integer
              description: Message ID
            input:
              type: string
              description: User input
            response:
              type: string
              description: Chatbot response from trained data
            model:
              type: string
              description: Model used
            timestamp:
              type: string
              description: ISO timestamp
      400:
        description: Invalid request (missing text or text too long)
      404:
        description: Model not found
      500:
        description: Server error
    """
    try:
        data = request.get_json() or {}
        text = data.get('text', '').strip()
        model_name = data.get('model', 'hybrid').lower()
        
        if not text:
            return jsonify({'error': 'text field is required'}), 400
        
        if len(text) > 500:
            return jsonify({'error': 'text too long (max 500 chars)'}), 400
        
        if model_name not in models:
            return jsonify({
                'error': f'Unknown model: {model_name}',
                'available': list(models.keys())
            }), 404
        
        # Get response
        model = models[model_name]
        
        # Handle different model types
        if hasattr(model, 'get_response'):
            response = model.get_response(text)
        elif hasattr(model, 'predict'):
            response = model.predict(text)
        elif callable(model):
            response = model(text)
        else:
            response = str(model)
        
        # Save to history
        entry = {
            'id': len(chat_history) + 1,
            'input': text,
            'response': response,
            'model': model_name,
            'timestamp': datetime.now().isoformat()
        }
        chat_history.append(entry)
        
        return jsonify(entry), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/chat/<model_name>', methods=['POST'])
def chat_model(model_name):
    """
    Send message to specific model
    ---
    tags:
      - Chat
    parameters:
      - name: model_name
        in: path
        required: true
        type: string
      - name: body
        in: body
        schema:
          type: object
          required:
            - text
          properties:
            text:
              type: string
    responses:
      200:
        description: Response
      404:
        description: Model not found
    """
    try:
        data = request.get_json() or {}
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({'error': 'text required'}), 400
        
        if model_name not in models:
            return jsonify({'error': f'Unknown model: {model_name}'}), 404
        
        model = models[model_name]
        
        if hasattr(model, 'get_response'):
            response = model.get_response(text)
        elif hasattr(model, 'predict'):
            response = model.predict(text)
        elif callable(model):
            response = model(text)
        else:
            response = str(model)
        
        entry = {
            'input': text,
            'response': response,
            'model': model_name,
            'timestamp': datetime.now().isoformat()
        }
        chat_history.append(entry)
        
        return jsonify(entry), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/chat-list', methods=['GET'])
def chat_list():
    """
    Get chat history
    ---
    tags:
      - History
    parameters:
      - name: limit
        in: query
        type: integer
        default: 50
      - name: model
        in: query
        type: string
    responses:
      200:
        description: Chat history
    """
    limit = request.args.get('limit', 50, type=int)
    model_filter = request.args.get('model', None)
    
    history = chat_history
    if model_filter:
        history = [h for h in history if h['model'] == model_filter]
    
    return jsonify({
        'total': len(history),
        'messages': history[-limit:]
    }), 200


@app.route('/api/chat-list', methods=['DELETE'])
def clear_chat_list():
    """
    Clear chat history
    ---
    tags:
      - History
    responses:
      200:
        description: History cleared
    """
    global chat_history
    count = len(chat_history)
    chat_history = []
    
    return jsonify({
        'message': 'History cleared',
        'cleared': count
    }), 200


@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Not found'}), 404


@app.errorhandler(500)
def error(e):
    return jsonify({'error': 'Server error'}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
