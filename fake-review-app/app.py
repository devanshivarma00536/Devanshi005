import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.express as px
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import random
import time

# Set page configuration
st.set_page_config(
    page_title="Fake Review Detection & Generation",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Define paths
DATASET_PATH = "C:/Users/acer/Desktop/special project 1/fake reviews dataset.csv"

# Application title and description
st.title("Fake Review Detection & Generation")
st.markdown(
    """This application uses machine learning to detect fake reviews and generate synthetic reviews 
    for research purposes. Built on the ArtiFact dataset of real and AI-generated product reviews."""
)

# Initialize session state variables if they don't exist
if 'dataset_loaded' not in st.session_state:
    st.session_state.dataset_loaded = False
    
if 'detector_trained' not in st.session_state:
    st.session_state.detector_trained = False
    
if 'model' not in st.session_state:
    st.session_state.model = None
    
if 'data' not in st.session_state:
    st.session_state.data = None

# Function to load dataset
def load_dataset():
    try:
        # Read the CSV file
        data = pd.read_csv(DATASET_PATH)
        
        # Preprocess the dataset
        # Ensure all required columns exist
        required_columns = ['category', 'rating', 'label', 'text_']
        
        # Check column names and rename if needed
        column_mapping = {}
        for col in data.columns:
            # Check for text column variants
            if col.lower() in ['text', 'review', 'review_text', 'content']:
                column_mapping[col] = 'text_'
            # Check for label column variants
            elif col.lower() in ['label', 'is_fake', 'fake', 'type']:
                column_mapping[col] = 'label'
            # Check for rating column variants
            elif col.lower() in ['rating', 'stars', 'score']:
                column_mapping[col] = 'rating'
            # Check for category column variants
            elif col.lower() in ['category', 'product_category', 'type']:
                column_mapping[col] = 'category'
                
        # Apply column renaming if needed
        if column_mapping:
            data = data.rename(columns=column_mapping)
        
        # Create missing columns with default values if they don't exist
        for col in required_columns:
            if col not in data.columns:
                if col == 'category':
                    data[col] = 'unknown'
                elif col == 'rating':
                    data[col] = 3  # Default middle rating
                elif col == 'label':
                    data[col] = 'OR'  # Default to original/real
                elif col == 'text_':
                    data[col] = ''  # Empty text
                    
        # Convert rating to numeric if it's not already
        if data['rating'].dtype not in ['int64', 'float64']:
            data['rating'] = pd.to_numeric(data['rating'], errors='coerce')
            data['rating'] = data['rating'].fillna(3)  # Fill NA with default
            
        # Standardize label values
        # Map various label formats to our standard: 'CG' for fake, 'OR' for real
        label_mapping = {
            # Common fake indicators
            'fake': 'CG', 'computer_generated': 'CG', 'cg': 'CG', 'ai': 'CG', 'machine': 'CG', '1': 'CG', 'true': 'CG',
            # Common real indicators
            'real': 'OR', 'original': 'OR', 'or': 'OR', 'human': 'OR', '0': 'OR', 'false': 'OR'
        }
        
        # Apply label standardization
        data['label'] = data['label'].astype(str).str.lower()
        data['label'] = data['label'].map(lambda x: label_mapping.get(x, x))
        
        # Final validation - ensure labels are either 'CG' or 'OR'
        valid_labels = ['CG', 'OR']
        data['label'] = data['label'].apply(lambda x: x if x in valid_labels else 'OR')
        
        # Ensure text column has string values
        data['text_'] = data['text_'].astype(str)
        
        # Drop rows with empty text
        data = data[data['text_'].str.strip() != '']
        
        # Store the preprocessed data
        st.session_state.data = data
        st.session_state.dataset_loaded = True
        st.success("Dataset loaded and preprocessed successfully!")
        return True
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return False

# Sidebar navigation
page = st.sidebar.selectbox(
    "Select a page", 
    ["Home", "Detect Reviews", "Generate Reviews", "Dataset Statistics", "About"]
)

# Dataset load button in sidebar
with st.sidebar.expander("Dataset Controls"):
    if st.button("Load Dataset"):
        with st.spinner("Loading dataset... This may take a moment."):
            load_dataset()
    
    if st.session_state.dataset_loaded and not st.session_state.detector_trained:
        if st.button("Train Detection Model"):
            with st.spinner("Training model... This may take a few minutes."):
                try:
                    # Get the data
                    data = st.session_state.data
                    
                    # Prepare features (X) and target (y)
                    X = data['text_']
                    y = (data['label'] == 'CG').astype(int)  # 1 for fake (CG), 0 for real
                    
                    # Split the data
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42
                    )
                    
                    # Create a simple pipeline with TF-IDF and Logistic Regression
                    model = Pipeline([
                        ('tfidf', TfidfVectorizer(max_features=10000)),
                        ('clf', LogisticRegression(C=1.0, max_iter=1000))
                    ])
                    
                    # Train the model
                    model.fit(X_train, y_train)
                    
                    # Save the model to session state
                    st.session_state.model = model
                    st.session_state.detector_trained = True
                    
                    # Evaluate the model
                    accuracy = model.score(X_test, y_test)
                    st.success(f"Model trained successfully with accuracy: {accuracy:.4f}")
                except Exception as e:
                    st.error(f"Error training model: {e}")
    
    # Show dataset and model status
    st.write("Status:")
    st.write(f"Dataset loaded: {'✅' if st.session_state.dataset_loaded else '❌'}")
    st.write(f"Model trained: {'✅' if st.session_state.detector_trained else '❌'}")

# Fake review detection function
def detect_review(review_text):
    if not review_text or len(review_text.strip()) == 0:
        st.error("Please enter a review to analyze")
        return None
    
    # Check if model is trained
    if st.session_state.detector_trained and st.session_state.model is not None:
        # Use the trained model
        try:
            # Get probability predictions
            proba = st.session_state.model.predict_proba([review_text])[0]
            # Assuming binary classification (fake=1, real=0)
            fake_prob = proba[1]
            is_fake = fake_prob > 0.5
            
            return {
                'is_fake': bool(is_fake),
                'confidence': round(float(fake_prob if is_fake else 1 - fake_prob), 4),
                'class': 'fake' if is_fake else 'real',
                'review': review_text
            }
        except Exception as e:
            st.error(f"Error predicting with model: {e}")
            return mock_predict(review_text)
    else:
        # Use mock prediction
        return mock_predict(review_text)

# Mock prediction function for when model is not trained
def mock_predict(text):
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
        'class': 'fake' if is_fake else 'real',
        'review': text
    }

# Generate fake review function
def generate_review(product_name, rating, sentiment, length):
    # Validate inputs
    if not product_name or len(product_name.strip()) == 0:
        st.error("Please enter a product name")
        return None
        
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
    
    return {
        'generated_review': review,
        'product_name': product_name,
        'parameters': {
            'rating': rating,
            'sentiment': sentiment,
            'length': length
        }
    }

# Page rendering based on selection
if page == "Home":
    # Home page
    st.header("Welcome to the Fake Review Detection & Generation System")
    
    # Feature cards in columns
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### ud83dudd0d Fake Review Detection")
        st.markdown(
            "Our AI model can analyze product reviews and determine if they are genuine or fake "
            "with high accuracy. Simply paste any review text and get instant results."
        )
        st.button("Try Detection", on_click=lambda: st.session_state.update({"page": "Detect Reviews"}))
    
    with col2:
        st.markdown("### ud83dudcdd Review Generation")
        st.markdown(
            "Generate realistic product reviews for research and benchmarking purposes. "
            "Customize by product type, rating, sentiment, and length."
        )
        st.button("Try Generation", on_click=lambda: st.session_state.update({"page": "Generate Reviews"}))
    
    with col3:
        st.markdown("### ud83dudcca Dataset Insights")
        st.markdown(
            "Explore statistics and patterns from the ArtiFact dataset. "
            "Understand the characteristics of real vs. fake reviews."
        )
        st.button("View Dataset", on_click=lambda: st.session_state.update({"page": "Dataset Statistics"}))
    
    # Status alerts
    if not st.session_state.dataset_loaded:
        st.warning("⚠️ The dataset is not currently loaded. Some features may be limited.")
    
    if not st.session_state.detector_trained and st.session_state.dataset_loaded:
        st.info("ℹ️ The detection model is not trained yet. Detection results will use a mock implementation.")

elif page == "Detect Reviews":
    # Detect reviews page
    st.header("Fake Review Detector")
    st.markdown(
        "Enter a product review below to determine if it's real or fake. Our AI model will analyze the text "
        "and provide a prediction with confidence score."
    )
    
    # Review input
    review_text = st.text_area("Review Text", height=150, placeholder="Paste a product review here...")
    
    # Analyze button
    if st.button("Analyze Review"):
        if not review_text or len(review_text.strip()) == 0:
            st.error("Please enter a review to analyze")
        else:
            with st.spinner("Analyzing review..."):
                # Add a small delay to simulate processing
                time.sleep(1)
                
                # Get prediction
                result = detect_review(review_text)
                
                if result:
                    # Display result
                    col1, col2 = st.columns([3, 1])
                    
                    with col1:
                        st.markdown("### Analysis Result")
                    
                    with col2:
                        if result['is_fake']:
                            st.error("FAKE REVIEW")
                        else:
                            st.success("REAL REVIEW")
                    
                    # Confidence meter
                    st.markdown(f"**Confidence:** {result['confidence'] * 100:.2f}%")
                    st.progress(result['confidence'])
                    
                    # Review text
                    st.markdown("### Analyzed Review:")
                    st.markdown(f">{result['review']}")
                    
                    # Interpretation
                    st.markdown("### Interpretation:")
                    if result['is_fake']:
                        st.markdown(
                            f"This review has been classified as fake with {result['confidence'] * 100:.2f}% confidence. "
                            "It may have been generated by AI or written with deceptive intent."
                        )
                    else:
                        st.markdown(
                            f"This review appears to be genuine with {result['confidence'] * 100:.2f}% confidence. "
                            "It likely represents an authentic customer experience."
                        )
                    
                    # Model info
                    if not st.session_state.detector_trained:
                        st.info("Note: This prediction was made using a mock implementation since the model is not trained.")

elif page == "Generate Reviews":
    # Generate reviews page
    st.header("Fake Review Generator")
    st.markdown(
        "Generate synthetic product reviews for research and benchmarking purposes. "
        "Customize the parameters below to create different types of reviews."
    )
    
    # Form for review generation
    with st.form("review_generation_form"):
        # Product name
        product_name = st.text_input("Product Name", placeholder="e.g., Wireless Headphones")
        
        # Parameters in columns
        col1, col2, col3 = st.columns(3)
        
        with col1:
            rating = st.select_slider(
                "Rating",
                options=[1, 2, 3, 4, 5],
                value=5,
                format_func=lambda x: f"{x} {'Star' if x == 1 else 'Stars'}"
            )
        
        with col2:
            sentiment = st.selectbox(
                "Sentiment",
                options=["positive", "negative", "neutral", "auto"],
                index=0,
                format_func=lambda x: x.capitalize() if x != "auto" else "Auto (Based on Rating)"
            )
        
        with col3:
            length = st.selectbox(
                "Review Length",
                options=["short", "medium", "long"],
                index=1,
                format_func=lambda x: x.capitalize()
            )
        
        # Generate button
        generate_button = st.form_submit_button("Generate Review")
    
    # Handle generation
    if generate_button:
        if not product_name or len(product_name.strip()) == 0:
            st.error("Please enter a product name")
        else:
            with st.spinner("Generating review..."):
                # Add a small delay to simulate processing
                time.sleep(1)
                
                # Generate review
                result = generate_review(product_name, rating, sentiment, length)
                
                if result:
                    # Display generated review
                    st.markdown("### Generated Review")
                    st.markdown(f">{result['generated_review']}")
                    
                    # Parameters used
                    st.markdown("### Parameters Used")
                    params_col1, params_col2, params_col3, params_col4 = st.columns(4)
                    
                    with params_col1:
                        st.metric("Product", result['product_name'])
                    
                    with params_col2:
                        st.metric("Rating", f"{result['parameters']['rating']} ⭐")
                    
                    with params_col3:
                        st.metric("Sentiment", result['parameters']['sentiment'].capitalize())
                    
                    with params_col4:
                        st.metric("Length", result['parameters']['length'].capitalize())
                    
                    # Copy button
                    if st.button("Copy to Clipboard"):
                        st.write("Review copied to clipboard! (Note: This is simulated in Streamlit)")

elif page == "Dataset Statistics":
    # Dataset statistics page
    st.header("ArtiFact Dataset Statistics")
    
    if not st.session_state.dataset_loaded:
        st.warning("Dataset not loaded. Please load the dataset from the sidebar to view statistics.")
        st.info("The dataset contains 40,432 reviews, perfectly balanced with 50% real and 50% fake reviews across various product categories.")
        
        # Show visualizations even if dataset is not loaded yet
        st.subheader("Dataset Preview Visualizations")
        
        # Check if visualization directory exists
        import os
        vis_dir = "visualizations"
        if os.path.exists(vis_dir):
            # Display visualizations in tabs
            tabs = st.tabs(["Rating Distribution", "Real vs Fake", "Review Length", "Top Categories", "Rating by Label"])
            
            with tabs[0]:
                if os.path.exists(os.path.join(vis_dir, "rating_distribution.png")):
                    st.image(os.path.join(vis_dir, "rating_distribution.png"), caption="Distribution of Ratings")
                    st.markdown("Most reviews in the dataset are 5-star reviews (60.7%), followed by 4-star reviews (19.7%).")
            
            with tabs[1]:
                if os.path.exists(os.path.join(vis_dir, "label_distribution.png")):
                    st.image(os.path.join(vis_dir, "label_distribution.png"), caption="Distribution of Real vs Fake Reviews")
                    st.markdown("The dataset is perfectly balanced with 20,216 real reviews (OR) and 20,216 fake reviews (CG).")
            
            with tabs[2]:
                if os.path.exists(os.path.join(vis_dir, "review_length_by_label.png")):
                    st.image(os.path.join(vis_dir, "review_length_by_label.png"), caption="Review Length by Label")
                    st.markdown("Real reviews (OR) tend to be longer (avg. 397 characters) than fake reviews (CG) (avg. 306 characters).")
            
            with tabs[3]:
                if os.path.exists(os.path.join(vis_dir, "top_categories.png")):
                    st.image(os.path.join(vis_dir, "top_categories.png"), caption="Top 10 Product Categories")
                    st.markdown("The dataset covers a wide range of product categories, with Kindle Store, Books, and Pet Supplies being the most common.")
            
            with tabs[4]:
                if os.path.exists(os.path.join(vis_dir, "rating_by_label.png")):
                    st.image(os.path.join(vis_dir, "rating_by_label.png"), caption="Rating Distribution by Label")
                    st.markdown("Both real and fake reviews tend to have high ratings, with 5-star reviews being the most common in both categories.")
        else:
            st.info("Run the analyze_dataset.py script to generate visualizations.")
        
        if st.button("Load Dataset Now"):
            with st.spinner("Loading dataset... This may take a moment."):
                if load_dataset():
                    st.experimental_rerun()
    else:
        # Get dataset statistics
        data = st.session_state.data
        
        # Calculate statistics
        try:
            # Count records by label
            label_counts = data['label'].value_counts().to_dict()
            
            # Count records by rating
            rating_counts = data['rating'].value_counts().to_dict()
            # Convert numeric keys to strings for JSON serialization
            rating_counts = {str(k): v for k, v in rating_counts.items()}
            
            # Count records by category
            category_counts = data['category'].value_counts().to_dict()
            
            # Calculate average review length
            data['text_length'] = data['text_'].apply(lambda x: len(str(x)))
            avg_length = data['text_length'].mean()
            
            # Calculate average length by label
            avg_length_by_label = data.groupby('label')['text_length'].mean().to_dict()
            
            # Display key metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Reviews", f"{len(data):,}")
            
            with col2:
                fake_count = label_counts.get('CG', 0)
                st.metric("Fake Reviews", f"{fake_count:,}")
            
            with col3:
                real_count = label_counts.get('OR', 0)
                st.metric("Real Reviews", f"{real_count:,}")
            
            with col4:
                st.metric("Avg. Review Length", f"{avg_length:.1f} chars")
            
            # Rating distribution chart
            st.subheader("Rating Distribution")
            if rating_counts:
                # Convert to DataFrame for plotting
                rating_df = pd.DataFrame({
                    'Rating': [f"{k} Star{'s' if k != '1' else ''}" for k in rating_counts.keys()],
                    'Count': list(rating_counts.values())
                })
                
                fig = px.bar(
                    rating_df, 
                    x='Rating', 
                    y='Count',
                    color='Count',
                    color_continuous_scale='blues',
                    title="Distribution of Ratings"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Category distribution
            st.subheader("Top Categories")
            if category_counts:
                # Convert to DataFrame for plotting
                category_df = pd.DataFrame({
                    'Category': [k.replace('_', ' & ') for k in category_counts.keys()],
                    'Count': list(category_counts.values())
                }).sort_values('Count', ascending=False).head(10)
                
                fig = px.bar(
                    category_df, 
                    x='Count', 
                    y='Category',
                    orientation='h',
                    color='Count',
                    color_continuous_scale='greens',
                    title="Top 10 Product Categories"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Sample reviews
            st.subheader("Sample Reviews")
            
            # Filters
            filter_col1, filter_col2, filter_col3 = st.columns(3)
            
            with filter_col1:
                label_filter = st.selectbox(
                    "Review Type",
                    options=["", "CG", "OR"],
                    format_func=lambda x: "All Types" if x == "" else "Fake (Computer Generated)" if x == "CG" else "Real (Original)"
                )
            
            with filter_col2:
                category_filter = st.selectbox(
                    "Category",
                    options=[""] + list(category_counts.keys())[:10],
                    format_func=lambda x: "All Categories" if x == "" else x.replace('_', ' & ')
                )
            
            with filter_col3:
                rating_filter = st.selectbox(
                    "Rating",
                    options=["", "1", "2", "3", "4", "5"],
                    format_func=lambda x: "All Ratings" if x == "" else f"{x} Star{'s' if x != '1' else ''}"
                )
            
            # Get sample reviews based on filters
            if st.button("Apply Filters"):
                # Filter the data
                filtered_data = data.copy()
                
                if label_filter:
                    filtered_data = filtered_data[filtered_data['label'] == label_filter]
                
                if category_filter:
                    filtered_data = filtered_data[filtered_data['category'] == category_filter]
                
                if rating_filter:
                    filtered_data = filtered_data[filtered_data['rating'] == int(rating_filter)]
                
                # Sample reviews
                if len(filtered_data) > 0:
                    samples = filtered_data.sample(min(5, len(filtered_data)))
                    
                    for _, review in samples.iterrows():
                        with st.expander(f"{review['category'].replace('_', ' & ')} - {review['rating']} Star{'s' if review['rating'] != 1 else ''} - {'Fake' if review['label'] == 'CG' else 'Real'}"):
                            st.markdown(f">{review['text_']}")
                else:
                    st.info("No reviews found matching the selected filters.")
            else:
                # Show some random samples on initial load
                samples = data.sample(5)
                
                for _, review in samples.iterrows():
                    with st.expander(f"{review['category'].replace('_', ' & ')} - {review['rating']} Star{'s' if review['rating'] != 1 else ''} - {'Fake' if review['label'] == 'CG' else 'Real'}"):
                        st.markdown(f">{review['text_']}")
            
            # Train model button
            if not st.session_state.detector_trained:
                st.subheader("Train Detection Model")
                st.markdown("Train a machine learning model to detect fake reviews using this dataset.")
                
                if st.button("Train Model"):
                    with st.spinner("Training model... This may take a few minutes."):
                        try:
                            # Prepare features (X) and target (y)
                            X = data['text_']
                            y = (data['label'] == 'CG').astype(int)  # 1 for fake (CG), 0 for real
                            
                            # Split the data
                            X_train, X_test, y_train, y_test = train_test_split(
                                X, y, test_size=0.2, random_state=42
                            )
                            
                            # Create a simple pipeline with TF-IDF and Logistic Regression
                            model = Pipeline([
                                ('tfidf', TfidfVectorizer(max_features=10000)),
                                ('clf', LogisticRegression(C=1.0, max_iter=1000))
                            ])
                            
                            # Train the model
                            model.fit(X_train, y_train)
                            
                            # Save the model to session state
                            st.session_state.model = model
                            st.session_state.detector_trained = True
                            
                            # Evaluate the model
                            accuracy = model.score(X_test, y_test)
                            st.success(f"Model trained successfully with accuracy: {accuracy:.4f}")
                        except Exception as e:
                            st.error(f"Error training model: {e}")
        except Exception as e:
            st.error(f"Error calculating statistics: {e}")

elif page == "About":
    # About page
    st.header("About This Application")
    
    st.markdown("""
    ### Fake Review Detection and Generation System
    
    This application demonstrates the capabilities of machine learning in detecting and generating fake reviews.
    It was built as part of a project to study the characteristics of AI-generated product reviews and develop
    methods to distinguish them from genuine human-written reviews.
    
    #### Key Features
    
    - **Fake Review Detection**: Analyze product reviews to determine if they are genuine or fake
    - **Review Generation**: Create synthetic reviews for research and benchmarking
    - **Dataset Exploration**: Explore statistics and patterns in the ArtiFact dataset
    
    #### How It Works
    
    The detection model uses natural language processing techniques to identify patterns and characteristics
    that differentiate between human-written and AI-generated reviews. The generation model uses templates and
    language patterns to create realistic-looking fake reviews.
    
    #### Dataset
    
    The ArtiFact dataset contains a collection of real and AI-generated product reviews across various categories.
    This dataset serves as the foundation for training our detection models and understanding the characteristics
    of fake reviews.
    
    #### Technologies Used
    
    - **Python**: Core programming language
    - **Streamlit**: Web application framework
    - **Scikit-learn**: Machine learning library
    - **Pandas**: Data manipulation and analysis
    - **Plotly**: Interactive data visualization
    
    #### Disclaimer
    
    This application is intended for educational and research purposes only. The generation of fake reviews
    is demonstrated to help understand and combat deceptive practices in e-commerce and review platforms.
    """)
    
    # Footer
    st.markdown("---")
    st.markdown("© 2025 Fake Review Detection & Generation System")
