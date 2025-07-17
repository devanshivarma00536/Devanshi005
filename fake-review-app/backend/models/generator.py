import random
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

class FakeReviewGenerator:
    def __init__(self, model_path=None):
        """
        Initialize the fake review generator model.
        
        Args:
            model_path: Path to a pre-trained model. If None, will use a mock implementation.
        """
        self.model_loaded = False
        self.model = None
        self.tokenizer = None
        
        # Try to load the model if path is provided
        if model_path:
            try:
                self.tokenizer = GPT2Tokenizer.from_pretrained(model_path)
                self.model = GPT2LMHeadModel.from_pretrained(model_path)
                self.model_loaded = True
                print(f"Model loaded from {model_path}")
            except Exception as e:
                print(f"Error loading model: {e}")
                print("Falling back to mock implementation")
        else:
            print("No model path provided. Using mock implementation.")
            
            # For the mock implementation, we'll use a smaller pre-trained model if available
            try:
                self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
                self.model = GPT2LMHeadModel.from_pretrained('gpt2')
                self.model_loaded = True
                print("Loaded default GPT-2 model for mock implementation")
            except Exception as e:
                print(f"Could not load default model: {e}")
    
    def _mock_generate(self, product_name, rating, sentiment, length):
        """
        A mock implementation that returns template-based fake reviews.
        This is used when no model is available.
        
        Args:
            product_name: Name of the product
            rating: Rating (1-5)
            sentiment: Desired sentiment (positive, negative, neutral)
            length: Desired length (short, medium, long)
            
        Returns:
            Generated review text
        """
        # Templates based on sentiment
        positive_templates = [
            "I absolutely love this {product}! It's the best purchase I've made in years.",
            "This {product} exceeded all my expectations. Highly recommend to anyone!",
            "The {product} is amazing. I can't imagine my life without it now.",
            "Five stars for this {product}! It works perfectly and arrived quickly.",
            "I'm extremely satisfied with my {product}. It's worth every penny."
        ]
        
        negative_templates = [
            "I'm disappointed with this {product}. It didn't work as advertised.",
            "Save your money and avoid this {product}. Complete waste of time.",
            "The {product} broke after just a few days. Very poor quality.",
            "I regret buying this {product}. It's not worth the price at all.",
            "This {product} is terrible. I've had nothing but problems with it."
        ]
        
        neutral_templates = [
            "The {product} is okay. Nothing special but it gets the job done.",
            "This {product} has some good features, but also some drawbacks.",
            "I've had this {product} for a month now. It's decent for the price.",
            "The {product} meets basic expectations but doesn't wow me.",
            "Not bad, not great. This {product} is just average overall."
        ]
        
        # Select template based on sentiment
        if sentiment.lower() == 'positive' or (sentiment.lower() == 'auto' and rating >= 4):
            template = random.choice(positive_templates)
        elif sentiment.lower() == 'negative' or (sentiment.lower() == 'auto' and rating <= 2):
            template = random.choice(negative_templates)
        else:
            template = random.choice(neutral_templates)
        
        # Replace product placeholder
        review = template.replace('{product}', product_name if product_name else 'product')
        
        # Add details based on length
        if length.lower() == 'medium' or length.lower() == 'long':
            details = [
                " The quality is impressive.",
                " I've been using it for several weeks now.",
                " The customer service was also excellent.",
                " It has all the features I was looking for.",
                " The price is very reasonable for what you get."
            ]
            review += random.choice(details)
        
        if length.lower() == 'long':
            conclusions = [
                " I would definitely buy from this brand again. Overall, a fantastic experience!",
                " I've already recommended it to all my friends and family. You won't regret this purchase!",
                " It's rare to find products this good nowadays. Definitely a satisfied customer here!",
                " If you're on the fence about buying this, just go for it. You'll be happy you did!",
                " This has become one of my favorite purchases this year. Absolutely no complaints!"
            ]
            review += random.choice(conclusions)
        
        return review
    
    def _model_generate(self, product_name, rating, sentiment, length):
        """
        Generate a review using the loaded transformer model.
        
        Args:
            product_name: Name of the product
            rating: Rating (1-5)
            sentiment: Desired sentiment (positive, negative, neutral)
            length: Desired length (short, medium, long)
            
        Returns:
            Generated review text
        """
        # Map length to max tokens
        length_to_tokens = {
            'short': 50,
            'medium': 100,
            'long': 200
        }
        max_length = length_to_tokens.get(length.lower(), 100)
        
        # Create a prompt based on the parameters
        sentiment_map = {
            'positive': 'excellent',
            'negative': 'terrible',
            'neutral': 'average'
        }
        
        sentiment_word = sentiment_map.get(sentiment.lower(), 'good')
        
        prompt = f"Write a {sentiment_word} review for the {product_name} with a {rating}-star rating:\n"
        
        # Tokenize the prompt
        inputs = self.tokenizer(prompt, return_tensors="pt")
        
        # Generate text
        with torch.no_grad():
            outputs = self.model.generate(
                inputs['input_ids'],
                max_length=max_length,
                temperature=0.8,
                top_p=0.9,
                repetition_penalty=1.2,
                do_sample=True,
                num_return_sequences=1
            )
        
        # Decode the generated text
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove the prompt from the generated text
        if generated_text.startswith(prompt):
            generated_text = generated_text[len(prompt):].strip()
        
        return generated_text
    
    def generate(self, product_name="", rating=5, sentiment="positive", length="medium"):
        """
        Generate a fake review based on the given parameters.
        
        Args:
            product_name: Name of the product
            rating: Rating (1-5)
            sentiment: Desired sentiment (positive, negative, neutral)
            length: Desired length (short, medium, long)
            
        Returns:
            Generated review text
        """
        # Validate inputs
        if rating not in range(1, 6):
            rating = 5  # Default to 5 stars
            
        if sentiment.lower() not in ['positive', 'negative', 'neutral', 'auto']:
            sentiment = 'auto'  # Default to auto (based on rating)
            
        if length.lower() not in ['short', 'medium', 'long']:
            length = 'medium'  # Default to medium length
            
        # Auto-determine sentiment based on rating if set to 'auto'
        if sentiment.lower() == 'auto':
            if rating >= 4:
                sentiment = 'positive'
            elif rating <= 2:
                sentiment = 'negative'
            else:
                sentiment = 'neutral'
        
        # Generate the review
        if self.model_loaded and self.tokenizer is not None and self.model is not None:
            try:
                return self._model_generate(product_name, rating, sentiment, length)
            except Exception as e:
                print(f"Error generating with model: {e}")
                print("Falling back to mock implementation")
                return self._mock_generate(product_name, rating, sentiment, length)
        else:
            return self._mock_generate(product_name, rating, sentiment, length)
