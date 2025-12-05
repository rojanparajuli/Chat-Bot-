#!/usr/bin/env python3
"""
Initial analysis of dialogs.txt dataset
"""

import pandas as pd
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set up paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH = os.path.join(BASE_DIR, 'raw_data', 'dialogs.txt')
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed_dialogs.csv')

def load_and_parse_data():
    """Load and parse the dialog data"""
    print("Loading data...")
    
    with open(RAW_DATA_PATH, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    conversations = []
    skipped_lines = []
    
    for i, line in enumerate(lines):
        line = line.strip()
        if '\t' in line:
            parts = line.split('\t', 1)
            if len(parts) == 2:
                utterance, response = parts
                conversations.append({
                    'id': i,
                    'input': utterance,
                    'response': response,
                    'input_length': len(utterance),
                    'response_length': len(response),
                    'total_length': len(utterance) + len(response)
                })
            else:
                skipped_lines.append((i, line))
        else:
            skipped_lines.append((i, line))
    
    df = pd.DataFrame(conversations)
    print(f"Total lines in file: {len(lines)}")
    print(f"Successfully parsed: {len(df)}")
    print(f"Skipped lines: {len(skipped_lines)}")
    
    return df, skipped_lines

def basic_statistics(df):
    """Calculate basic statistics"""
    print("\n=== BASIC STATISTICS ===")
    print(f"Total conversation pairs: {len(df)}")
    print(f"Average input length: {df['input_length'].mean():.2f} characters")
    print(f"Average response length: {df['response_length'].mean():.2f} characters")
    print(f"Max input length: {df['input_length'].max()} characters")
    print(f"Max response length: {df['response_length'].max()} characters")
    
    # Show sample
    print("\n=== SAMPLE DIALOGUES ===")
    for i in range(5):
        print(f"\nPair {i+1}:")
        print(f"Input: {df.iloc[i]['input']}")
        print(f"Response: {df.iloc[i]['response']}")
        print("-" * 50)

def analyze_topics(df):
    """Try to identify common topics"""
    print("\n=== TOPIC ANALYSIS ===")
    
    # Simple keyword-based topic detection
    topics_keywords = {
        'greeting': ['hi', 'hello', 'hey', 'how are', 'how\'s it'],
        'weather': ['weather', 'rain', 'sunny', 'hot', 'cold', 'temperature'],
        'school': ['school', 'class', 'teacher', 'homework', 'student', 'college'],
        'movie': ['movie', 'film', 'cinema', 'watch', 'theater'],
        'food': ['eat', 'food', 'dinner', 'lunch', 'restaurant', 'hungry'],
        'family': ['mom', 'dad', 'parent', 'family', 'brother', 'sister'],
        'work': ['work', 'job', 'boss', 'office', 'promotion']
    }
    
    topic_counts = Counter()
    
    for _, row in df.iterrows():
        text = (row['input'] + ' ' + row['response']).lower()
        for topic, keywords in topics_keywords.items():
            if any(keyword in text for keyword in keywords):
                topic_counts[topic] += 1
    
    print("Topic distribution:")
    for topic, count in topic_counts.most_common():
        percentage = (count / len(df)) * 100
        print(f"  {topic}: {count} pairs ({percentage:.1f}%)")

def save_processed_data(df):
    """Save processed data to CSV"""
    os.makedirs(os.path.join(BASE_DIR, 'data'), exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"\nProcessed data saved to: {PROCESSED_DATA_PATH}")

def create_visualizations(df):
    """Create basic visualizations"""
    print("\nCreating visualizations...")
    
    # Create results directory
    viz_dir = os.path.join(BASE_DIR, 'results', 'visualizations')
    os.makedirs(viz_dir, exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8')
    
    # 1. Length distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].hist(df['input_length'], bins=30, alpha=0.7, color='skyblue')
    axes[0].set_title('Input Length Distribution')
    axes[0].set_xlabel('Characters')
    axes[0].set_ylabel('Frequency')
    
    axes[1].hist(df['response_length'], bins=30, alpha=0.7, color='lightcoral')
    axes[1].set_title('Response Length Distribution')
    axes[1].set_xlabel('Characters')
    axes[1].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'length_distribution.png'), dpi=150)
    
    # 2. Scatter plot of input vs response length
    plt.figure(figsize=(8, 6))
    plt.scatter(df['input_length'], df['response_length'], alpha=0.5)
    plt.title('Input vs Response Length')
    plt.xlabel('Input Length (characters)')
    plt.ylabel('Response Length (characters)')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(viz_dir, 'length_scatter.png'), dpi=150)
    
    # 3. Most common words (simple version)
    from collections import Counter
    import re
    
    all_text = ' '.join(df['input'].tolist() + df['response'].tolist()).lower()
    words = re.findall(r'\b\w+\b', all_text)
    word_counts = Counter(words).most_common(20)
    
    words, counts = zip(*word_counts)
    
    plt.figure(figsize=(10, 6))
    plt.barh(words[::-1], counts[::-1])
    plt.title('Top 20 Most Common Words')
    plt.xlabel('Frequency')
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'common_words.png'), dpi=150)
    
    print(f"Visualizations saved to: {viz_dir}")

def main():
    """Main function"""
    print("=" * 60)
    print("DIALOGUE DATASET ANALYSIS")
    print("=" * 60)
    
    # Load data
    df, skipped = load_and_parse_data()
    
    if len(df) == 0:
        print("No valid data found!")
        return
    
    # Basic statistics
    basic_statistics(df)
    
    # Topic analysis
    analyze_topics(df)
    
    # Save processed data
    save_processed_data(df)
    
    # Create visualizations
    create_visualizations(df)
    
    # Save skipped lines
    if skipped:
        skipped_path = os.path.join(BASE_DIR, 'data', 'skipped_lines.txt')
        with open(skipped_path, 'w') as f:
            for line_num, line in skipped:
                f.write(f"Line {line_num}: {line}\n")
        print(f"\nSkipped lines saved to: {skipped_path}")
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE!")
    print("=" * 60)

if __name__ == "__main__":
    main()
