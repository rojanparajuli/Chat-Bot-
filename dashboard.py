#!/usr/bin/env python3
"""
Interactive Dashboard for Dialogue Chatbot Project
Visualizes project metrics, model performance, and data statistics
"""

import os
import pickle
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULTS_DIR = os.path.join(BASE_DIR, 'results', 'visualizations')
os.makedirs(RESULTS_DIR, exist_ok=True)


class DialogueProjectDashboard:
    """Create visualizations for the dialogue project"""
    
    def __init__(self):
        self.models_info = {}
        self.data_stats = {}
        self.load_project_data()
    
    def load_project_data(self):
        """Load all project data"""
        print("📊 Loading project data...")
        self.load_models()
        self.load_data_stats()
    
    def load_models(self):
        """Load and inspect trained models"""
        print("📦 Loading models...")
        model_files = {
            'hybrid': 'hybrid_chatbot.pkl',
            'retrieval': 'retrieval_chatbot.pkl',
            'rule_based': 'rule_based_chatbot.pkl'
        }
        
        for model_name, filename in model_files.items():
            path = os.path.join(MODELS_DIR, filename)
            if os.path.exists(path):
                try:
                    with open(path, 'rb') as f:
                        model = pickle.load(f)
                        self.models_info[model_name] = {
                            'status': 'loaded',
                            'file': filename,
                            'size_mb': os.path.getsize(path) / (1024 * 1024),
                            'type': type(model).__name__,
                            'timestamp': datetime.fromtimestamp(os.path.getmtime(path))
                        }
                    print(f"  ✓ {model_name}: {filename}")
                except Exception as e:
                    print(f"  ✗ {model_name}: {str(e)}")
                    self.models_info[model_name] = {'status': 'error', 'error': str(e)}
            else:
                print(f"  ⚠ {model_name}: File not found")
                self.models_info[model_name] = {'status': 'not_found'}
    
    def load_data_stats(self):
        """Load data statistics"""
        print("📈 Loading data statistics...")
        
        csv_files = {
            'processed': 'processed_dialogs.csv',
            'train': 'split/train.csv',
            'test': 'split/test.csv',
            'val': 'split/val.csv',
        }
        
        for name, filename in csv_files.items():
            path = os.path.join(DATA_DIR, filename)
            if os.path.exists(path):
                try:
                    df = pd.read_csv(path)
                    self.data_stats[name] = {
                        'rows': len(df),
                        'columns': len(df.columns),
                        'file': filename,
                        'size_mb': os.path.getsize(path) / (1024 * 1024)
                    }
                    print(f"  ✓ {name}: {len(df)} rows, {len(df.columns)} columns")
                except Exception as e:
                    print(f"  ✗ {name}: {str(e)}")
    
    def create_project_overview(self):
        """Create project overview visualization"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('📊 Dialogue Chatbot Project Overview', fontsize=16, fontweight='bold')
        
        # 1. Model Status
        ax = axes[0, 0]
        models_status = self.models_info
        statuses = [info.get('status', 'unknown') for info in models_status.values()]
        status_counts = pd.Series(statuses).value_counts()
        colors = {'loaded': '#2ecc71', 'error': '#e74c3c', 'not_found': '#95a5a6'}
        ax.bar(status_counts.index, status_counts.values, 
               color=[colors.get(s, '#3498db') for s in status_counts.index])
        ax.set_title('Model Status', fontweight='bold')
        ax.set_ylabel('Count')
        for i, v in enumerate(status_counts.values):
            ax.text(i, v + 0.05, str(v), ha='center', fontweight='bold')
        
        # 2. Model Sizes
        ax = axes[0, 1]
        sizes = {}
        for name, info in models_status.items():
            if 'size_mb' in info:
                sizes[name] = info['size_mb']
        if sizes:
            ax.barh(list(sizes.keys()), list(sizes.values()), color='#3498db')
            ax.set_title('Model File Sizes', fontweight='bold')
            ax.set_xlabel('Size (MB)')
            for i, (k, v) in enumerate(sizes.items()):
                ax.text(v + 0.01, i, f'{v:.2f} MB', va='center')
        
        # 3. Dataset Split
        ax = axes[1, 0]
        if self.data_stats:
            data_names = list(self.data_stats.keys())
            data_rows = [self.data_stats[k]['rows'] for k in data_names]
            colors_list = ['#3498db', '#e74c3c', '#f39c12', '#2ecc71']
            ax.bar(data_names, data_rows, color=colors_list[:len(data_names)])
            ax.set_title('Dataset Sizes', fontweight='bold')
            ax.set_ylabel('Number of Rows')
            for i, v in enumerate(data_rows):
                ax.text(i, v + 10, str(v), ha='center', fontweight='bold')
        
        # 4. Project Statistics
        ax = axes[1, 1]
        ax.axis('off')
        stats_text = f"""
        📦 MODELS: {len(self.models_info)} total
        ✓ Loaded: {sum(1 for m in self.models_info.values() if m.get('status') == 'loaded')}
        
        📊 DATA SPLITS: {len(self.data_stats)} files
        
        📁 PROJECT SIZE:
        Models: {sum(m.get('size_mb', 0) for m in self.models_info.values()):.1f} MB
        
        🕐 Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        """
        ax.text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
                verticalalignment='center', bbox=dict(boxstyle='round', 
                facecolor='#ecf0f1', alpha=0.8))
        
        plt.tight_layout()
        output_path = os.path.join(RESULTS_DIR, '01_project_overview.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        plt.close()
    
    def create_data_analysis(self):
        """Create data analysis visualization"""
        if not self.data_stats:
            print("⚠ No data to analyze")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('📈 Data Analysis', fontsize=16, fontweight='bold')
        
        # 1. Dataset Distribution
        ax = axes[0, 0]
        datasets = list(self.data_stats.keys())
        rows = [self.data_stats[d]['rows'] for d in datasets]
        colors = plt.cm.Set3(np.linspace(0, 1, len(datasets)))
        wedges, texts, autotexts = ax.pie(rows, labels=datasets, autopct='%1.1f%%',
                                           colors=colors, startangle=90)
        ax.set_title('Dataset Distribution', fontweight='bold')
        
        # 2. Data Statistics Table
        ax = axes[0, 1]
        ax.axis('off')
        table_data = []
        for name, stats in self.data_stats.items():
            table_data.append([
                name.upper(),
                f"{stats['rows']:,}",
                stats['columns'],
                f"{stats['size_mb']:.2f} MB"
            ])
        
        table = ax.table(cellText=table_data,
                        colLabels=['Dataset', 'Rows', 'Columns', 'Size'],
                        cellLoc='center', loc='center',
                        colColours=['#34495e']*4)
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        ax.set_title('Dataset Statistics', fontweight='bold', pad=20)
        
        # 3. Cumulative Data Growth
        ax = axes[1, 0]
        if 'train' in self.data_stats and 'test' in self.data_stats and 'val' in self.data_stats:
            splits = ['Train', 'Test', 'Val']
            sizes = [self.data_stats['train']['rows'], 
                    self.data_stats['test']['rows'],
                    self.data_stats['val']['rows']]
            cumulative = np.cumsum(sizes)
            ax.plot(splits, cumulative, marker='o', linewidth=2, markersize=8, color='#3498db')
            ax.fill_between(range(len(splits)), cumulative, alpha=0.3, color='#3498db')
            ax.set_title('Cumulative Data Distribution', fontweight='bold')
            ax.set_ylabel('Cumulative Rows')
            for i, v in enumerate(cumulative):
                ax.text(i, v + 20, str(v), ha='center', fontweight='bold')
        
        # 4. Memory Usage
        ax = axes[1, 1]
        sizes_mb = {}
        for name, stats in self.data_stats.items():
            sizes_mb[name] = stats['size_mb']
        if sizes_mb:
            ax.barh(list(sizes_mb.keys()), list(sizes_mb.values()), color='#e74c3c')
            ax.set_title('File Sizes', fontweight='bold')
            ax.set_xlabel('Size (MB)')
            for i, (k, v) in enumerate(sizes_mb.items()):
                ax.text(v + 0.01, i, f'{v:.2f} MB', va='center')
        
        plt.tight_layout()
        output_path = os.path.join(RESULTS_DIR, '02_data_analysis.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        plt.close()
    
    def create_model_comparison(self):
        """Create model comparison visualization"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle('🤖 Model Comparison', fontsize=16, fontweight='bold')
        
        # 1. Model Status Radar
        ax = axes[0]
        models = list(self.models_info.keys())
        status_score = []
        for model in models:
            info = self.models_info[model]
            if info.get('status') == 'loaded':
                status_score.append(100)
            elif info.get('status') == 'error':
                status_score.append(50)
            else:
                status_score.append(0)
        
        ax.barh(models, status_score, color=['#2ecc71' if s == 100 else '#e74c3c' for s in status_score])
        ax.set_xlim(0, 100)
        ax.set_xlabel('Status Score (%)')
        ax.set_title('Model Load Status', fontweight='bold')
        for i, v in enumerate(status_score):
            ax.text(v + 2, i, f'{v}%', va='center', fontweight='bold')
        
        # 2. Model Types
        ax = axes[1]
        ax.axis('off')
        model_info_text = "MODEL INFORMATION\n" + "=" * 40 + "\n\n"
        for name, info in self.models_info.items():
            model_info_text += f"📌 {name.upper()}\n"
            model_info_text += f"  Status: {info.get('status', 'unknown')}\n"
            if 'size_mb' in info:
                model_info_text += f"  Size: {info['size_mb']:.2f} MB\n"
            if 'type' in info:
                model_info_text += f"  Type: {info['type']}\n"
            model_info_text += "\n"
        
        ax.text(0.1, 0.5, model_info_text, fontsize=10, family='monospace',
                verticalalignment='center', bbox=dict(boxstyle='round', 
                facecolor='#ecf0f1', alpha=0.8))
        
        plt.tight_layout()
        output_path = os.path.join(RESULTS_DIR, '03_model_comparison.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        plt.close()
    
    def create_summary_report(self):
        """Create a text summary report"""
        report_path = os.path.join(RESULTS_DIR, 'PROJECT_REPORT.txt')
        
        with open(report_path, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("📊 DIALOGUE CHATBOT PROJECT REPORT\n")
            f.write("=" * 70 + "\n\n")
            
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Models Section
            f.write("🤖 TRAINED MODELS\n")
            f.write("-" * 70 + "\n")
            for name, info in self.models_info.items():
                f.write(f"\n{name.upper()}:\n")
                for key, value in info.items():
                    if isinstance(value, float):
                        f.write(f"  {key}: {value:.2f}\n")
                    else:
                        f.write(f"  {key}: {value}\n")
            
            # Data Section
            f.write("\n\n📊 DATASET INFORMATION\n")
            f.write("-" * 70 + "\n")
            for name, stats in self.data_stats.items():
                f.write(f"\n{name.upper()}:\n")
                for key, value in stats.items():
                    f.write(f"  {key}: {value}\n")
            
            # Summary
            f.write("\n\n📈 PROJECT SUMMARY\n")
            f.write("-" * 70 + "\n")
            total_models = len(self.models_info)
            loaded_models = sum(1 for m in self.models_info.values() if m.get('status') == 'loaded')
            total_data_size = sum(s['size_mb'] for s in self.data_stats.values())
            total_model_size = sum(m.get('size_mb', 0) for m in self.models_info.values())
            
            f.write(f"\nTotal Models: {total_models}\n")
            f.write(f"Models Loaded: {loaded_models}/{total_models}\n")
            f.write(f"Total Data Size: {total_data_size:.2f} MB\n")
            f.write(f"Total Model Size: {total_model_size:.2f} MB\n")
            f.write(f"Total Project Size: {total_data_size + total_model_size:.2f} MB\n")
            f.write(f"\nDataset Splits: {len(self.data_stats)}\n")
            f.write(f"Total Rows: {sum(s['rows'] for s in self.data_stats.values())}\n")
        
        print(f"✓ Saved report: {report_path}")
    
    def generate_all_visualizations(self):
        """Generate all visualizations"""
        print("\n" + "=" * 70)
        print("🎨 GENERATING VISUALIZATIONS")
        print("=" * 70 + "\n")
        
        self.create_project_overview()
        self.create_data_analysis()
        self.create_model_comparison()
        self.create_summary_report()
        
        print("\n" + "=" * 70)
        print("✓ ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
        print("=" * 70)
        print(f"\n📁 Visualizations saved to: {RESULTS_DIR}")
        print("\nGenerated files:")
        print("  • 01_project_overview.png")
        print("  • 02_data_analysis.png")
        print("  • 03_model_comparison.png")
        print("  • PROJECT_REPORT.txt")


if __name__ == '__main__':
    dashboard = DialogueProjectDashboard()
    dashboard.generate_all_visualizations()
