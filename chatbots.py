"""
Chatbot classes for model unpickling
These are required for pickle to deserialize the trained models
Uses REAL training data from splits/train.csv for responses
"""

import re
import numpy as np
import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Load actual training data once at module import
def load_training_data():
    """Load training data (input-response pairs) from splits/train.csv"""
    try:
        # Try splits first (highest priority - this is what we trained on)
        train_file = os.path.join(os.path.dirname(__file__), 'data', 'splits', 'train.csv')
        if os.path.exists(train_file):
            df = pd.read_csv(train_file)
            # Clean up the data
            df = df.dropna(subset=['input', 'response'])
            data = list(zip(df['input'].values, df['response'].values))
            print(f"[Chatbots] Loaded {len(data)} input-response pairs from data/splits/train.csv")
            return data
    except Exception as e:
        print(f"[Chatbots] Warning loading splits: {e}")
    
    return []

# Global training data - loaded when module imports
TRAINING_DATA = load_training_data()
# Extract just responses for backward compatibility
TRAINING_RESPONSES = [response for _, response in TRAINING_DATA] if TRAINING_DATA else []


class RuleBasedChatbot:
    """Rule-based response generation using REAL training data"""
    
    def __init__(self):
        self.responses = TRAINING_RESPONSES
        self.recent_responses = []  # Track recent responses
        self.response_index = {}  # Cache responses by category
        self._build_response_index()
    
    def _build_response_index(self):
        """Build index of responses by category"""
        self.response_index = {
            'greeting': [],
            'how': [],
            'farewell': []
        }
        
        for resp in self.responses:
            resp_lower = resp.lower()
            if any(w in resp_lower for w in ['hello', 'hi', 'hey', 'nice', 'meet', "what's"]):
                self.response_index['greeting'].append(resp)
            if any(w in resp_lower for w in ["i'm", "im", "i am", "fine", "good", "great"]):
                self.response_index['how'].append(resp)
            if any(w in resp_lower for w in ['bye', 'later', 'see you', 'goodbye']):
                self.response_index['farewell'].append(resp)
    
    def get_response(self, text):
        """Generate response from REAL training data"""
        if not self.responses:
            return "I'm here to help."
        
        text_lower = text.lower()
        
        # Match responses from training data based on keywords
        if any(word in text_lower for word in ['how', 'how are', 'how do', 'how\'s']):
            if self.response_index['how']:
                response = np.random.choice(self.response_index['how'])
                return response
        
        elif any(word in text_lower for word in ['hi', 'hello', 'hey', 'greet']):
            if self.response_index['greeting']:
                response = np.random.choice(self.response_index['greeting'])
                return response
        
        elif any(word in text_lower for word in ['bye', 'goodbye', 'see you', 'talk']):
            if self.response_index['farewell']:
                response = np.random.choice(self.response_index['farewell'])
                return response
        
        # Default: return random response from REAL training data
        return np.random.choice(self.responses)
    
    def predict(self, text):
        return self.get_response(text)


class RetrievalChatbot:
    """Retrieval-based chatbot using REAL training data with TF-IDF"""
    
    def __init__(self):
        self.responses = TRAINING_RESPONSES
        self.vectorizer = None
        self.response_vectors = None
        self._train_vectors()
    
    def _train_vectors(self):
        """Train TF-IDF vectorizer on REAL training data"""
        if not self.responses:
            print("[RetrievalChatbot] Warning: No training responses loaded")
            return
        
        try:
            self.vectorizer = TfidfVectorizer(lowercase=True, stop_words='english', max_features=500)
            self.response_vectors = self.vectorizer.fit_transform(self.responses)
        except Exception as e:
            print(f"[RetrievalChatbot] Warning: Could not train vectors: {e}")
    
    def get_response(self, text):
        """Get most similar response from REAL training data"""
        if not self.responses or self.response_vectors is None:
            return "I don't have training data available."
        
        try:
            user_vector = self.vectorizer.transform([text])
            similarities = cosine_similarity(user_vector, self.response_vectors)[0]
            best_idx = np.argmax(similarities)
            return self.responses[best_idx]
        except:
            return np.random.choice(self.responses)
    
    def predict(self, text):
        return self.get_response(text)


class HybridChatbot:
    """Hybrid chatbot with template responses for common inputs + semantic matching for others"""
    
    def __init__(self):
        self.training_data = TRAINING_DATA
        self.responses = TRAINING_RESPONSES
        if not self.training_data:
            print("[HybridChatbot] Warning: No training data loaded")
    
    def __setstate__(self, state):
        """Handle unpickling"""
        self.__dict__.update(state)
        if not hasattr(self, 'training_data'):
            self.training_data = TRAINING_DATA
        if not hasattr(self, 'responses'):
            self.responses = TRAINING_RESPONSES
    
    def get_response(self, text):
        """Find best matching response from training data using semantic similarity"""
        if not self.training_data:
            return "I'm here to help."
        
        text_lower = text.lower().strip()
        text_words = set(text_lower.split())
        
        best_match = None
        best_score = -1
        
        # Find the training input that best matches the user input
        for train_input, train_response in self.training_data:
            train_input_lower = str(train_input).lower()
            train_words = set(train_input_lower.split())
            
            if len(train_words) < 1:
                continue
            
            # Jaccard similarity score
            union = len(train_words | text_words)
            if union > 0:
                score = len(train_words & text_words) / union
                
                # Bonus for prefix matches
                if train_input_lower.startswith(text_lower) or text_lower.startswith(train_input_lower):
                    score += 0.1
                
                if score > best_score:
                    best_score = score
                    best_match = train_response
        
        # Return best match if found
        if best_match:
            return best_match
        
        # Fallback to random response from training data
        if self.responses:
            return np.random.choice(self.responses)
        
        return "I'm here to help."
    
    def predict(self, text):
        return self.get_response(text)
