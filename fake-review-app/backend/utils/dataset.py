import pandas as pd
import os
import random

class DatasetHandler:
    def __init__(self, dataset_path=None):
        """
        Initialize the dataset handler.
        
        Args:
            dataset_path: Path to the CSV dataset file
        """
        self.dataset_path = dataset_path
        self.data = None
        self.loaded = False
        
        # Try to load the dataset if path is provided
        if dataset_path and os.path.exists(dataset_path):
            try:
                self.load_dataset()
            except Exception as e:
                print(f"Error loading dataset: {e}")
    
    def load_dataset(self):
        """
        Load the dataset from the CSV file.
        """
        try:
            # Read the CSV file with appropriate encoding
            self.data = pd.read_csv(self.dataset_path, encoding='utf-8')
            self.loaded = True
            print(f"Dataset loaded successfully with {len(self.data)} records")
            
            # Print dataset info
            print("Dataset columns:", self.data.columns.tolist())
            print("Sample data:")
            print(self.data.head())
            
            return True
        except Exception as e:
            print(f"Failed to load dataset: {e}")
            self.loaded = False
            return False
    
    def get_stats(self):
        """
        Get statistics about the dataset.
        
        Returns:
            Dictionary with dataset statistics
        """
        if not self.loaded or self.data is None:
            return {
                "error": "Dataset not loaded",
                "loaded": False
            }
        
        try:
            # Count records by label
            label_counts = self.data['label'].value_counts().to_dict()
            
            # Count records by rating
            rating_counts = self.data['rating'].value_counts().to_dict()
            # Convert numeric keys to strings for JSON serialization
            rating_counts = {str(k): v for k, v in rating_counts.items()}
            
            # Count records by category
            category_counts = self.data['category'].value_counts().to_dict()
            
            # Calculate average review length
            self.data['text_length'] = self.data['text_'].apply(lambda x: len(str(x)))
            avg_length = self.data['text_length'].mean()
            
            # Calculate average length by label
            avg_length_by_label = self.data.groupby('label')['text_length'].mean().to_dict()
            
            return {
                "total_reviews": len(self.data),
                "label_distribution": label_counts,
                "rating_distribution": rating_counts,
                "category_distribution": dict(list(category_counts.items())[:10]),  # Top 10 categories
                "avg_review_length": round(avg_length, 2),
                "avg_length_by_label": {k: round(v, 2) for k, v in avg_length_by_label.items()},
                "loaded": True
            }
        except Exception as e:
            print(f"Error calculating stats: {e}")
            return {
                "error": str(e),
                "loaded": True
            }
    
    def get_sample_reviews(self, label=None, category=None, rating=None, count=5):
        """
        Get sample reviews from the dataset.
        
        Args:
            label: Filter by label (e.g., 'CG' for computer-generated)
            category: Filter by category
            rating: Filter by rating
            count: Number of samples to return
            
        Returns:
            List of sample reviews
        """
        if not self.loaded or self.data is None:
            return []
        
        filtered_data = self.data.copy()
        
        # Apply filters
        if label is not None:
            filtered_data = filtered_data[filtered_data['label'] == label]
        
        if category is not None:
            filtered_data = filtered_data[filtered_data['category'] == category]
        
        if rating is not None:
            filtered_data = filtered_data[filtered_data['rating'] == rating]
        
        # If no data after filtering, return empty list
        if len(filtered_data) == 0:
            return []
        
        # Sample random reviews
        if len(filtered_data) <= count:
            samples = filtered_data
        else:
            samples = filtered_data.sample(count)
        
        # Convert to list of dictionaries
        return samples.to_dict('records')
    
    def get_training_data(self, test_size=0.2, random_state=42):
        """
        Split the dataset into training and testing sets.
        
        Args:
            test_size: Proportion of the dataset to include in the test split
            random_state: Random seed for reproducibility
            
        Returns:
            Dictionary with training and testing data
        """
        if not self.loaded or self.data is None:
            return None
        
        try:
            from sklearn.model_selection import train_test_split
            
            # Prepare features (X) and target (y)
            X = self.data['text_']
            y = (self.data['label'] == 'CG').astype(int)  # 1 for fake (CG), 0 for real
            
            # Split the data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
            
            return {
                'X_train': X_train,
                'X_test': X_test,
                'y_train': y_train,
                'y_test': y_test
            }
        except Exception as e:
            print(f"Error splitting data: {e}")
            return None
