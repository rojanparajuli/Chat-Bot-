#!/usr/bin/env python3
"""
Preprocess dialog data for machine learning
"""

import pandas as pd
import numpy as np
import re
import os
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_data():
    """Load processed data"""
    data_path = os.path.join(BASE_DIR, 'data', 'processed_dialogs.csv')
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} dialog pairs")
    return df

def clean_text(text):
    """Clean text data"""
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Add basic punctuation if missing
    if text and text[-1] not in '.!?':
        text += '.'
    
    return text

def preprocess_data(df):
    """Preprocess the dataframe"""
    print("Cleaning text...")
    
    # Clean inputs and responses
    df['input_clean'] = df['input'].apply(clean_text)
    df['response_clean'] = df['response'].apply(clean_text)
    
    # Calculate clean lengths
    df['input_clean_length'] = df['input_clean'].str.len()
    df['response_clean_length'] = df['response_clean'].str.len()
    
    # Filter out very short or very long dialogues
    min_length = 5
    max_length = 200
    
    initial_count = len(df)
    df = df[
        (df['input_clean_length'] >= min_length) &
        (df['input_clean_length'] <= max_length) &
        (df['response_clean_length'] >= min_length) &
        (df['response_clean_length'] <= max_length)
    ]
    
    removed = initial_count - len(df)
    print(f"Removed {removed} pairs (too short/long)")
    print(f"Remaining: {len(df)} pairs")
    
    return df

def split_data(df):
    """Split data into train, validation, test sets"""
    print("\nSplitting data...")
    
    # First split: 80% train, 20% temp
    train_df, temp_df = train_test_split(
        df, test_size=0.2, random_state=42
    )
    
    # Split temp into validation and test (50% each of temp)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=42
    )
    
    print(f"Training set: {len(train_df)} pairs")
    print(f"Validation set: {len(val_df)} pairs")
    print(f"Test set: {len(test_df)} pairs")
    
    return train_df, val_df, test_df

def save_datasets(train_df, val_df, test_df):
    """Save the split datasets"""
    save_dir = os.path.join(BASE_DIR, 'data', 'split')
    os.makedirs(save_dir, exist_ok=True)
    
    train_df.to_csv(os.path.join(save_dir, 'train.csv'), index=False)
    val_df.to_csv(os.path.join(save_dir, 'val.csv'), index=False)
    test_df.to_csv(os.path.join(save_dir, 'test.csv'), index=False)
    
    print(f"\nDatasets saved to: {save_dir}")
    
    # Also save a sample for quick testing
    sample_size = min(100, len(train_df))
    train_df.sample(sample_size, random_state=42).to_csv(
        os.path.join(save_dir, 'train_sample.csv'), index=False
    )
    print(f"Sample of {sample_size} pairs saved for testing")

def main():
    """Main preprocessing function"""
    print("=" * 60)
    print("DATA PREPROCESSING")
    print("=" * 60)
    
    # Load data
    df = load_data()
    
    # Preprocess
    df = preprocess_data(df)
    
    # Split data
    train_df, val_df, test_df = split_data(df)
    
    # Save
    save_datasets(train_df, val_df, test_df)
    
    # Save full cleaned dataset
    full_path = os.path.join(BASE_DIR, 'data', 'cleaned_dialogs.csv')
    df.to_csv(full_path, index=False)
    print(f"\nFull cleaned dataset: {full_path}")
    
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE!")
    print("=" * 60)

if __name__ == "__main__":
    main()

