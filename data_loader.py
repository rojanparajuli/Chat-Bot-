#!/usr/bin/env python3
"""
Data loader for trained models
Loads models and training data from pickle and CSV files
"""

import os
import pickle
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Import chatbot classes for pickle deserialization
from chatbots import HybridChatbot, RetrievalChatbot, RuleBasedChatbot

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR = os.path.join(BASE_DIR, 'data')

class ModelLoader:
    """Load trained models from pickle files"""
    
    @staticmethod
    def load_model(model_name):
        """Load a trained model from pickle"""
        model_file = os.path.join(MODELS_DIR, f'{model_name}_chatbot.pkl')
        
        if not os.path.exists(model_file):
            raise FileNotFoundError(f"Model file not found: {model_file}")
        
        try:
            with open(model_file, 'rb') as f:
                model = pickle.load(f)
            return model
        except Exception as e:
            raise Exception(f"Failed to load model {model_name}: {str(e)}")
    
    @staticmethod
    def load_training_data():
        """Load training data from CSV"""
        try:
            # Try to load processed dialogs
            csv_file = os.path.join(DATA_DIR, 'processed_dialogs.csv')
            if os.path.exists(csv_file):
                df = pd.read_csv(csv_file)
                return df
            
            # Fallback to simple dialogs
            csv_file = os.path.join(DATA_DIR, 'simple_dialogs.csv')
            if os.path.exists(csv_file):
                df = pd.read_csv(csv_file)
                return df
            
            # Fallback to parsed dialogs
            csv_file = os.path.join(DATA_DIR, 'parsed_dialogs.csv')
            if os.path.exists(csv_file):
                df = pd.read_csv(csv_file)
                return df
            
            return None
        except Exception as e:
            print(f"Error loading training data: {str(e)}")
            return None

class SimpleRetrieval:
    """Simple retrieval model using TF-IDF"""
    
    def __init__(self, responses=None):
        self.responses = responses or []
        self.vectorizer = None
        self.response_vectors = None
        
        if responses:
            self.train(responses)
    
    def train(self, responses):
        """Train on responses"""
        self.responses = responses
        if responses:
            self.vectorizer = TfidfVectorizer(lowercase=True, stop_words='english', max_features=1000)
            self.response_vectors = self.vectorizer.fit_transform(responses)
    
    def get_response(self, user_input):
        """Get most similar response"""
        if not self.responses or self.response_vectors is None:
            return "I don't have training data available."
        
        try:
            user_vector = self.vectorizer.transform([user_input])
            similarities = cosine_similarity(user_vector, self.response_vectors)[0]
            best_idx = np.argmax(similarities)
            
            if len(similarities) > 0 and similarities[best_idx] > 0.0:
                return self.responses[best_idx]
            
            return "I'm not sure how to respond to that. Could you rephrase?"
        except Exception as e:
            if len(self.responses) > 0:
                return self.responses[np.random.randint(0, len(self.responses))]
            return "Sorry, I encountered an error processing your message."

# Load models
def get_all_models():
    """Load all available models"""
    models = {}
    model_names = ['hybrid', 'retrieval', 'rule_based']
    
    for model_name in model_names:
        try:
            model = ModelLoader.load_model(model_name)
            models[model_name] = {
                'model': model,
                'status': 'loaded',
                'error': None
            }
            print(f"✓ Loaded {model_name} from {model_name}_chatbot.pkl")
        except Exception as e:
            error_msg = str(e)
            models[model_name] = {
                'model': None,
                'status': 'error',
                'error': error_msg
            }
            print(f"✗ Failed to load {model_name}: {error_msg}")
    
    return models
