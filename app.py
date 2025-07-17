import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import os

# Streamlit app title
st.title("Fake Reviews Dataset Analysis")

# Set the dataset path
DATASET_PATH = "C:/Users/acer/Desktop/special project 1/fake reviews dataset.csv"

# Load the dataset
st.header("Loading Dataset")
st.write(f"Dataset Path: `{DATASET_PATH}`")

try:
    # Read the CSV file
    data = pd.read_csv(DATASET_PATH)
    st.success(f"Dataset loaded successfully with {len(data)} rows and {len(data.columns)} columns.")
    
    # Display the first few rows
    st.subheader("First 5 Rows of Raw Data")
    st.dataframe(data.head())
    
    # Display column information
    st.subheader("Column Information")
    st.write(f"Columns in dataset: {list(data.columns)}")
    
    # Preprocess the dataset
    st.header("Preprocessing Dataset")
    
    # Check column names and rename if needed
    column_mapping = {}
    for col in data.columns:
        if col.lower() in ['text', 'review', 'review_text', 'content']:
            column_mapping[col] = 'text_'
        elif col.lower() in ['label', 'is_fake', 'fake', 'type']:
            column_mapping[col] = 'label'
        elif col.lower() in ['rating', 'stars', 'score']:
            column_mapping[col] = 'rating'
        elif col.lower() in ['category', 'product_category', 'type']:
            column_mapping[col] = 'category'
    
    if column_mapping:
        data = data.rename(columns=column_mapping)
        st.write(f"Renamed columns: {column_mapping}")
    else:
        st.write("No column renaming needed.")
    
    # Required columns
    required_columns = ['category', 'rating', 'label', 'text_']
    for col in required_columns:
        if col not in data.columns:
            if col == 'category':
                data[col] = 'unknown'
            elif col == 'rating':
                data[col] = 3
            elif col == 'label':
                data[col] = 'OR'
            elif col == 'text_':
                data[col] = ''
            st.write(f"Created missing column '{col}' with default values.")
    
    # Convert rating to numeric
    if data['rating'].dtype not in ['int64', 'float64']:
        data['rating'] = pd.to_numeric(data['rating'], errors='coerce').fillna(3)
        st.write("Converted 'rating' column to numeric.")
    
    # Standardize label values
    label_mapping = {
        'fake': 'CG', 'computer_generated': 'CG', 'cg': 'CG', 'ai': 'CG', 'machine': 'CG', '1': 'CG', 'true': 'CG',
        'real': 'OR', 'original': 'OR', 'or': 'OR', 'human': 'OR', '0': 'OR', 'false': 'OR'
    }
    data['label'] = data['label'].astype(str).str.lower().map(lambda x: label_mapping.get(x, 'OR'))
    
    # Ensure text column has string values
    data['text_'] = data['text_'].astype(str)
    
    # Drop rows with empty text
    empty_text_count = len(data[data['text_'].str.strip() == ''])
    if empty_text_count > 0:
        data = data[data['text_'].str.strip() != '']
        st.write(f"Removed {empty_text_count} rows with empty text.")
    
    # Display the first few rows after preprocessing
    st.subheader("First 5 Rows After Preprocessing")
    st.dataframe(data.head())
    
    # Dataset statistics
    st.header("Dataset Statistics")
    st.write(f"Total number of reviews: {len(data)}")
    
    # Count by label
    label_counts = data['label'].value_counts()
    st.write("Reviews by Label:")
    st.bar_chart(label_counts)
    
    # Count by rating
    rating_counts = data['rating'].value_counts().sort_index()
    st.write("Reviews by Rating:")
    st.bar_chart(rating_counts)
    
    # Count by category
    category_counts = data['category'].value_counts().head(10)
    st.write("Top 10 Categories:")
    st.bar_chart(category_counts)
    
    # Average review length
    data['text_length'] = data['text_'].apply(len)
    avg_length = data['text_length'].mean()
    st.write(f"Average review length: {avg_length:.2f} characters.")
    
    # Average length by label
    avg_length_by_label = data.groupby('label')['text_length'].mean()
    st.write("Average Review Length by Label:")
    st.bar_chart(avg_length_by_label)
    
    # Visualizations
    st.header("Visualizations")
    
    # Rating distribution
    st.subheader("Rating Distribution")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.countplot(x='rating', data=data, palette='Blues', ax=ax)
    st.pyplot(fig)
    
    # Label distribution
    st.subheader("Label Distribution")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.countplot(x='label', data=data, palette=['#ff9999', '#66b3ff'], ax=ax)
    st.pyplot(fig)
    
    # Review length by label
    st.subheader("Review Length by Label")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(x='label', y='text_length', data=data, ax=ax)
    st.pyplot(fig)
    
    # Top 10 categories
    st.subheader("Top 10 Categories")
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.barplot(x=category_counts.values, y=category_counts.index, palette='Greens_r', ax=ax)
    st.pyplot(fig)
    
    st.success("Dataset analysis complete!")
    
except Exception as e:
    st.error(f"Error processing dataset: {e}")