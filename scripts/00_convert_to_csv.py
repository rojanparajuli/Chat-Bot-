#!/usr/bin/env python3
"""
Simple converter from dialogs.txt to CSV
"""

import pandas as pd
import os

# Set up paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH = os.path.join(BASE_DIR, 'raw_data', 'dialogs.txt')
OUTPUT_PATH = os.path.join(BASE_DIR, 'data', 'simple_dialogs.csv')

def main():
    print("Converting dialogs.txt to CSV...")
    
    # Read the file
    with open(RAW_DATA_PATH, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    print(f"Total lines in file: {len(lines)}")
    
    # Parse lines
    conversations = []
    
    for i, line in enumerate(lines):
        line = line.strip()
        if line:  # Skip empty lines
            if '\t' in line:
                parts = line.split('\t', 1)
                if len(parts) == 2:
                    input_text, response_text = parts
                    conversations.append({
                        'line_number': i + 1,
                        'input': input_text,
                        'response': response_text
                    })
    
    # Create DataFrame
    df = pd.DataFrame(conversations)
    
    # Create data directory if it doesn't exist
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    
    # Save to CSV
    df.to_csv(OUTPUT_PATH, index=False)
    
    print(f"Successfully converted {len(df)} dialog pairs")
    print(f"Saved to: {OUTPUT_PATH}")
    
    # Show first few rows
    print("\nFirst 5 rows:")
    print(df.head())
    
    # Basic stats
    print(f"\nAverage input length: {df['input'].str.len().mean():.1f} chars")
    print(f"Average response length: {df['response'].str.len().mean():.1f} chars")

if __name__ == "__main__":
    main()
