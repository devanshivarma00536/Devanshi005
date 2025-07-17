import random
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

class FakeReviewDetector:
    def __init__(self, model_path=None, dataset_handler=None):
        """
        Initialize the fake review detector model.
        
        Args:
            model_path: Path to a pre-trained model. If None, will use a mock implementation.
            dataset_handler: Instance of DatasetHandler to access the dataset
        """
        self.model_loaded = False
        self.model = None
        self.tokenizer = None
        self.dataset_handler = dataset_handler
        self.is_trained = False
        
        # Try to load the model if path is provided
        if model_path:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
                self.model_loaded = True
                self.is_trained = True
                print(f"Model loaded from {model_path}")
            except Exception as e:
                print(f"Error loading model: {e}")
                print("Falling back to mock implementation")
        else:
            print("No model path provided. Using mock implementation.")
    
    def _mock_predict(self, text):
        """
        A mock implementation that returns random predictions.
        This is used when no model is available.
        
        Args:
            text: The review text to classify
            
        Returns:
            Dictionary with prediction results
        """
        # Simple heuristics for demo purposes
        text_lower = text.lower()
        
        # Some simple rules to make the mock predictions seem more realistic
        fake_signals = [
            'amazing', 'best ever', 'incredible', 'perfect', 'absolutely',
            'changed my life', 'miracle', '100%', 'definitely', 'guaranteed'
        ]
        
        # Count how many fake signals are in the text
        signal_count = sum(1 for signal in fake_signals if signal in text_lower)
        
        # Base probability on signal count and length
        base_prob = min(0.3 + (signal_count * 0.1) + (len(text) < 50) * 0.2, 0.95)
        
        # Add some randomness
        is_fake = random.random() < base_prob
        confidence = random.uniform(0.7, 0.98) if is_fake else random.uniform(0.6, 0.9)
        
        return {
            'is_fake': is_fake,
            'confidence': round(confidence, 4),
            'class': 'fake' if is_fake else 'real'
        }
    
    def _model_predict(self, text):
        """
        Make a prediction using the loaded model.
        
        Args:
            text: The review text to classify
            
        Returns:
            Dictionary with prediction results
        """
        # Check if we're using a transformer model or scikit-learn pipeline
        if hasattr(self.model, 'predict_proba') and callable(getattr(self.model, 'predict_proba')):
            # This is a scikit-learn model with predict_proba
            try:
                # Get probability predictions
                proba = self.model.predict_proba([text])[0]
                # Assuming binary classification (fake=1, real=0)
                fake_prob = proba[1]
                is_fake = fake_prob > 0.5
                
                return {
                    'is_fake': bool(is_fake),
                    'confidence': round(float(fake_prob if is_fake else 1 - fake_prob), 4),
                    'class': 'fake' if is_fake else 'real'
                }
            except Exception as e:
                print(f"Error predicting with scikit-learn model: {e}")
                return self._mock_predict(text)
        elif self.tokenizer is not None:
            # This is a transformer model
            try:
                inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
                
                # Assuming binary classification (fake=1, real=0)
                fake_prob = probabilities[0][1].item()
                is_fake = fake_prob > 0.5
                
                return {
                    'is_fake': is_fake,
                    'confidence': round(fake_prob if is_fake else 1 - fake_prob, 4),
                    'class': 'fake' if is_fake else 'real'
                }
            except Exception as e:
                print(f"Error predicting with transformer model: {e}")
                return self._mock_predict(text)
        else:
            # Fallback to mock prediction
            print("No suitable model found, using mock prediction")
            return self._mock_predict(text)
    
    def predict(self, text):
        """
        Predict whether a review is fake or real.
        
        Args:
            text: The review text to classify
            
        Returns:
            Dictionary with prediction results
        """
        if not text or len(text.strip()) == 0:
            raise ValueError("Empty review text provided")
        
        if self.model_loaded:
            return self._model_predict(text)
        else:
            return self._mock_predict(text)
    
    def train(self, X_train=None, y_train=None):
        """
        Train the model using the dataset.
        
        Args:
            X_train: Training data features (review texts)
            y_train: Training data labels (1 for fake, 0 for real)
            
        Returns:
            True if training was successful, False otherwise
        """
        # If dataset handler is available and no training data provided, get it from there
        if X_train is None and y_train is None and self.dataset_handler is not None and self.dataset_handler.loaded:
            try:
                print("Getting training data from dataset handler...")
                training_data = self.dataset_handler.get_training_data()
                if training_data:
                    X_train = training_data['X_train']
                    y_train = training_data['y_train']
                    print(f"Training data loaded: {len(X_train)} samples")
                else:
                    print("Failed to get training data from dataset handler")
                    return False
            except Exception as e:
                print(f"Error getting training data: {e}")
                return False
        
        # If no training data available, return False
        if X_train is None or y_train is None:
            print("No training data available")
            return False
        
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import Pipeline
            
            # Create a simple pipeline with TF-IDF and Logistic Regression
            self.model = Pipeline([
                ('tfidf', TfidfVectorizer(max_features=10000)),
                ('clf', LogisticRegression(C=1.0, max_iter=1000))
            ])
            
            # Train the model
            print("Training model...")
            self.model.fit(X_train, y_train)
            
            self.model_loaded = True
            self.is_trained = True
            print("Model training completed successfully")
            return True
        except Exception as e:
            print(f"Error training model: {e}")
            return False
    
    def batch_predict(self, texts):
        """
        Predict whether multiple reviews are fake or real.
        
        Args:
            texts: List of review texts to classify
            
        Returns:
            List of dictionaries with prediction results
        """
        return [self.predict(text) for text in texts]
