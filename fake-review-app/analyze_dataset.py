import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set the dataset path
DATASET_PATH = "C:/Users/acer/Desktop/special project 1/fake reviews dataset.csv"

print("\n===== LOADING DATASET =====\n")
print(f"Loading dataset from: {DATASET_PATH}")

try:
    # Read the CSV file
    data = pd.read_csv(DATASET_PATH)
    print(f"Dataset loaded successfully with {len(data)} rows and {len(data.columns)} columns")
    
    # Display the first few rows
    print("\n===== FIRST 5 ROWS OF RAW DATA =====\n")
    print(data.head())
    
    # Display column information
    print("\n===== COLUMN INFORMATION =====\n")
    print(f"Columns in dataset: {list(data.columns)}")
    
    # Preprocess the dataset
    print("\n===== PREPROCESSING DATASET =====\n")
    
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
        print(f"Renamed columns: {column_mapping}")
    else:
        print("No column renaming needed")
    
    # Required columns
    required_columns = ['category', 'rating', 'label', 'text_']
    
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
            print(f"Created missing column '{col}' with default values")
    
    # Convert rating to numeric if it's not already
    if data['rating'].dtype not in ['int64', 'float64']:
        data['rating'] = pd.to_numeric(data['rating'], errors='coerce')
        data['rating'] = data['rating'].fillna(3)  # Fill NA with default
        print("Converted 'rating' column to numeric")
    
    # Standardize label values
    # Map various label formats to our standard: 'CG' for fake, 'OR' for real
    label_mapping = {
        # Common fake indicators
        'fake': 'CG', 'computer_generated': 'CG', 'cg': 'CG', 'ai': 'CG', 'machine': 'CG', '1': 'CG', 'true': 'CG',
        # Common real indicators
        'real': 'OR', 'original': 'OR', 'or': 'OR', 'human': 'OR', '0': 'OR', 'false': 'OR'
    }
    
    # Apply label standardization
    original_labels = data['label'].unique()
    data['label'] = data['label'].astype(str).str.lower()
    data['label'] = data['label'].map(lambda x: label_mapping.get(x, x))
    
    # Final validation - ensure labels are either 'CG' or 'OR'
    valid_labels = ['CG', 'OR']
    data['label'] = data['label'].apply(lambda x: x if x in valid_labels else 'OR')
    
    print(f"Original unique labels: {original_labels}")
    print(f"Standardized unique labels: {data['label'].unique()}")
    
    # Ensure text column has string values
    data['text_'] = data['text_'].astype(str)
    
    # Drop rows with empty text
    empty_text_count = len(data[data['text_'].str.strip() == ''])
    if empty_text_count > 0:
        data = data[data['text_'].str.strip() != '']
        print(f"Removed {empty_text_count} rows with empty text")
    
    # Display the first few rows after preprocessing
    print("\n===== FIRST 5 ROWS AFTER PREPROCESSING =====\n")
    print(data.head())
    
    # Dataset statistics
    print("\n===== DATASET STATISTICS =====\n")
    
    # Basic statistics
    print(f"Total number of reviews: {len(data)}")
    
    # Count by label
    label_counts = data['label'].value_counts()
    print(f"\nReviews by label:\n{label_counts}")
    print(f"Percentage of fake reviews: {label_counts.get('CG', 0) / len(data) * 100:.2f}%")
    
    # Count by rating
    rating_counts = data['rating'].value_counts().sort_index()
    print(f"\nReviews by rating:\n{rating_counts}")
    
    # Count by category
    category_counts = data['category'].value_counts()
    print(f"\nTop 10 categories:\n{category_counts.head(10)}")
    
    # Calculate average review length
    data['text_length'] = data['text_'].apply(len)
    avg_length = data['text_length'].mean()
    print(f"\nAverage review length: {avg_length:.2f} characters")
    
    # Average length by label
    avg_length_by_label = data.groupby('label')['text_length'].mean()
    print(f"\nAverage review length by label:\n{avg_length_by_label}")
    
    # Create and save visualizations
    print("\n===== CREATING VISUALIZATIONS =====\n")
    
    # Create output directory if it doesn't exist
    import os
    output_dir = "visualizations"
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Rating distribution
    plt.figure(figsize=(10, 6))
    sns.countplot(x='rating', data=data, palette='Blues')
    plt.title('Distribution of Ratings')
    plt.xlabel('Rating')
    plt.ylabel('Count')
    plt.savefig(os.path.join(output_dir, 'rating_distribution.png'))
    print("Saved rating distribution visualization")
    
    # 2. Label distribution
    plt.figure(figsize=(8, 6))
    sns.countplot(x='label', data=data, palette=['#ff9999', '#66b3ff'])
    plt.title('Distribution of Real vs Fake Reviews')
    plt.xlabel('Label (OR=Real, CG=Fake)')
    plt.ylabel('Count')
    plt.savefig(os.path.join(output_dir, 'label_distribution.png'))
    print("Saved label distribution visualization")
    
    # 3. Review length by label
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='label', y='text_length', data=data)
    plt.title('Review Length by Label')
    plt.xlabel('Label (OR=Real, CG=Fake)')
    plt.ylabel('Review Length (characters)')
    plt.savefig(os.path.join(output_dir, 'review_length_by_label.png'))
    print("Saved review length visualization")
    
    # 4. Top 10 categories
    plt.figure(figsize=(12, 8))
    top_categories = data['category'].value_counts().head(10)
    sns.barplot(x=top_categories.values, y=top_categories.index, palette='Greens_r')
    plt.title('Top 10 Product Categories')
    plt.xlabel('Count')
    plt.ylabel('Category')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'top_categories.png'))
    print("Saved top categories visualization")
    
    # 5. Rating distribution by label
    plt.figure(figsize=(10, 6))
    rating_label = pd.crosstab(data['rating'], data['label'])
    rating_label.plot(kind='bar', stacked=True, figsize=(10, 6), color=['#ff9999', '#66b3ff'])
    plt.title('Rating Distribution by Label')
    plt.xlabel('Rating')
    plt.ylabel('Count')
    plt.legend(title='Label', labels=['Fake (CG)', 'Real (OR)'])
    plt.savefig(os.path.join(output_dir, 'rating_by_label.png'))
    print("Saved rating by label visualization")
    
    # Sample reviews
    print("\n===== SAMPLE REVIEWS =====\n")
    
    # Sample of real reviews
    real_samples = data[data['label'] == 'OR'].sample(3)
    print("Real Reviews (OR):")
    for i, (_, review) in enumerate(real_samples.iterrows()):
        print(f"\n{i+1}. Category: {review['category']}, Rating: {review['rating']}")
        print(f"   {review['text_']}")
    
    # Sample of fake reviews
    fake_samples = data[data['label'] == 'CG'].sample(3)
    print("\nFake Reviews (CG):")
    for i, (_, review) in enumerate(fake_samples.iterrows()):
        print(f"\n{i+1}. Category: {review['category']}, Rating: {review['rating']}")
        print(f"   {review['text_']}")
    
    print("\n===== DATASET ANALYSIS COMPLETE =====\n")
    
except Exception as e:
    print(f"Error processing dataset: {e}")
