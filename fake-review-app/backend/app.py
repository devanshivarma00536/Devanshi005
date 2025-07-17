import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import random

# Import model utilities
from models.detector import FakeReviewDetector
from models.generator import FakeReviewGenerator
from utils.dataset import DatasetHandler

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Define dataset path
DATASET_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), 
                                          '..', '..', 'fake reviews dataset.csv'))

# Initialize dataset handler and models
dataset_handler = DatasetHandler(dataset_path=DATASET_PATH)
detector = FakeReviewDetector(dataset_handler=dataset_handler)
generator = FakeReviewGenerator()

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint to verify the API is running"""
    return jsonify({
        'status': 'healthy', 
        'message': 'API is running',
        'dataset_loaded': dataset_handler.loaded,
        'detector_trained': detector.is_trained
    })

@app.route('/api/detect', methods=['POST'])
def detect_review():
    """Endpoint to detect if a review is real or fake"""
    data = request.json
    
    if not data or 'review' not in data:
        return jsonify({'error': 'No review provided'}), 400
    
    review_text = data['review']
    
    # Get prediction from model
    try:
        result = detector.predict(review_text)
        return jsonify({
            'is_fake': result['is_fake'],
            'confidence': result['confidence'],
            'review': review_text
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/generate', methods=['POST'])
def generate_review():
    """Endpoint to generate a fake review based on input parameters"""
    data = request.json
    
    if not data:
        return jsonify({'error': 'No data provided'}), 400
    
    # Extract parameters with defaults
    product_name = data.get('product_name', '')
    rating = data.get('rating', 5)  # Default to 5-star
    sentiment = data.get('sentiment', 'positive')  # Default to positive
    length = data.get('length', 'medium')  # Default to medium length
    
    try:
        generated_review = generator.generate(
            product_name=product_name,
            rating=rating,
            sentiment=sentiment,
            length=length
        )
        
        return jsonify({
            'generated_review': generated_review,
            'product_name': product_name,
            'parameters': {
                'rating': rating,
                'sentiment': sentiment,
                'length': length
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/dataset/stats', methods=['GET'])
def dataset_stats():
    """Return statistics about the dataset"""
    if dataset_handler.loaded:
        stats = dataset_handler.get_stats()
        return jsonify(stats)
    else:
        # Fallback to mock data if dataset is not loaded
        stats = {
            'total_reviews': 10000,
            'label_distribution': {'CG': 5000, 'OR': 5000},
            'avg_review_length': 120,
            'avg_length_by_label': {'CG': 150, 'OR': 120},
            'categories': ['Electronics', 'Books', 'Home', 'Fashion', 'Beauty'],
            'rating_distribution': {
                '1': 1000,
                '2': 1500,
                '3': 2000,
                '4': 2500,
                '5': 3000
            },
            'loaded': False,
            'error': 'Dataset not loaded'
        }
        return jsonify(stats)

@app.route('/api/train', methods=['POST'])
def train_model():
    """Endpoint to train the fake review detector model"""
    if not dataset_handler.loaded:
        return jsonify({
            'success': False,
            'message': 'Dataset not loaded. Cannot train model.'
        }), 400
    
    # Get training parameters from request
    data = request.json or {}
    test_size = data.get('test_size', 0.2)
    random_state = data.get('random_state', 42)
    
    # Train the model
    try:
        success = detector.train()
        
        if success:
            return jsonify({
                'success': True,
                'message': 'Model trained successfully',
                'is_trained': detector.is_trained
            })
        else:
            return jsonify({
                'success': False,
                'message': 'Failed to train model. See server logs for details.'
            }), 500
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error training model: {str(e)}'
        }), 500

@app.route('/api/dataset/samples', methods=['GET'])
def get_sample_reviews():
    """Return sample reviews from the dataset"""
    label = request.args.get('label')
    category = request.args.get('category')
    rating = request.args.get('rating')
    if rating and rating.isdigit():
        rating = int(rating)
    count = request.args.get('count', default=5, type=int)
    
    if dataset_handler.loaded:
        samples = dataset_handler.get_sample_reviews(
            label=label,
            category=category,
            rating=rating,
            count=count
        )
        return jsonify(samples)
    else:
        # Return mock data if dataset is not loaded
        mock_samples = [
            {
                "category": "Electronics",
                "rating": 5,
                "label": "CG",
                "text_": "This product is amazing! Best purchase I've made all year."
            },
            {
                "category": "Home_and_Kitchen",
                "rating": 4,
                "label": "CG",
                "text_": "Very good quality, exactly as described. Would buy again."
            }
        ]
        return jsonify(mock_samples)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
