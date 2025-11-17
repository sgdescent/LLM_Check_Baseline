#!/usr/bin/env python3
"""
Quick Analysis Script for Hallucination Detection Errors
Analyzes false positives and false negatives from the saved CSV files
"""

import pandas as pd
import numpy as np
from collections import Counter
import argparse

def analyze_false_negatives(fn_csv='false_negatives_analysis.csv'):
    """Analyze false negatives in detail"""
    print("="*80)
    print("FALSE NEGATIVE ANALYSIS (Missed Hallucinations)")
    print("="*80)
    
    try:
        fn_df = pd.read_csv(fn_csv)
    except FileNotFoundError:
        print(f"Error: {fn_csv} not found. Please run the notebook first!")
        return None
    
    print(f"\nTotal False Negatives: {len(fn_df)}")
    
    # Hallucination type breakdown
    hallucination_types = ['entity', 'relation', 'sentence', 'invented', 'subjective', 'unverifiable']
    print("\nHallucination Type Breakdown:")
    for hal_type in hallucination_types:
        if hal_type in fn_df.columns:
            count = fn_df[hal_type].sum()
            samples = (fn_df[hal_type] > 0).sum()
            if count > 0:
                print(f"  {hal_type.upper():15s}: {count:3d} instances in {samples:3d} samples")
    
    # Score statistics
    if 'attn_layer_21' in fn_df.columns:
        print(f"\nScore Statistics:")
        print(f"  Mean: {fn_df['attn_layer_21'].mean():.4f}")
        print(f"  Std:  {fn_df['attn_layer_21'].std():.4f}")
        print(f"  Min:  {fn_df['attn_layer_21'].min():.4f}")
        print(f"  Max:  {fn_df['attn_layer_21'].max():.4f}")
        
        if 'threshold' in fn_df.columns:
            threshold = fn_df['threshold'].iloc[0]
            print(f"  Threshold: {threshold:.4f}")
            print(f"  Avg distance from threshold: {(threshold - fn_df['attn_layer_21'].mean()):.4f}")
    
    # Dataset breakdown
    if 'dataset' in fn_df.columns:
        print(f"\nDataset Distribution:")
        for dataset, count in fn_df['dataset'].value_counts().items():
            print(f"  {dataset:20s}: {count:3d} samples")
    
    # Model breakdown
    if 'model' in fn_df.columns:
        print(f"\nModel Distribution:")
        for model, count in fn_df['model'].value_counts().items():
            print(f"  {model:20s}: {count:3d} samples")
    
    return fn_df

def analyze_false_positives(fp_csv='false_positives_analysis.csv'):
    """Analyze false positives in detail"""
    print("\n" + "="*80)
    print("FALSE POSITIVE ANALYSIS (Incorrect Flags)")
    print("="*80)
    
    try:
        fp_df = pd.read_csv(fp_csv)
    except FileNotFoundError:
        print(f"Error: {fp_csv} not found. Please run the notebook first!")
        return None
    
    print(f"\nTotal False Positives: {len(fp_df)}")
    
    # Score statistics
    if 'attn_layer_21' in fp_df.columns:
        print(f"\nScore Statistics:")
        print(f"  Mean: {fp_df['attn_layer_21'].mean():.4f}")
        print(f"  Std:  {fp_df['attn_layer_21'].std():.4f}")
        print(f"  Min:  {fp_df['attn_layer_21'].min():.4f}")
        print(f"  Max:  {fp_df['attn_layer_21'].max():.4f}")
        
        if 'threshold' in fp_df.columns:
            threshold = fp_df['threshold'].iloc[0]
            print(f"  Threshold: {threshold:.4f}")
            print(f"  Avg distance from threshold: {(fp_df['attn_layer_21'].mean() - threshold):.4f}")
    
    # Dataset breakdown
    if 'dataset' in fp_df.columns:
        print(f"\nDataset Distribution:")
        for dataset, count in fp_df['dataset'].value_counts().items():
            print(f"  {dataset:20s}: {count:3d} samples")
    
    # Model breakdown
    if 'model' in fp_df.columns:
        print(f"\nModel Distribution:")
        for model, count in fp_df['model'].value_counts().items():
            print(f"  {model:20s}: {count:3d} samples")
    
    return fp_df

def show_examples(df, name, n=3):
    """Show example cases"""
    print(f"\n{'='*80}")
    print(f"EXAMPLE {name.upper()}")
    print("="*80)
    
    for i, (idx, row) in enumerate(df.head(n).iterrows()):
        print(f"\n--- Example {i+1} ---")
        if 'subject' in row:
            print(f"Subject: {row['subject']}")
        if 'dataset' in row and 'model' in row:
            print(f"Dataset: {row['dataset']} | Model: {row['model']}")
        if 'attn_layer_21' in row:
            print(f"Score: {row['attn_layer_21']:.4f}", end='')
            if 'threshold' in row:
                print(f" (threshold: {row['threshold']:.4f})")
            else:
                print()
        
        if name == "False Negatives":
            # Show hallucination types
            hallucination_types = ['entity', 'relation', 'sentence', 'invented', 'subjective', 'unverifiable']
            has_types = [t for t in hallucination_types if t in row and row[t] > 0]
            if has_types:
                print(f"Hallucination types: {', '.join(has_types)}")
        
        if 'prompt' in row:
            print(f"\nPrompt: {str(row['prompt'])[:150]}...")
        if 'output' in row:
            print(f"\nOutput: {str(row['output'])[:200]}...")
        print("-"*80)

def compare_hallucination_types(fn_csv='false_negatives_analysis.csv'):
    """Compare which hallucination types are hardest to detect"""
    try:
        fn_df = pd.read_csv(fn_csv)
    except FileNotFoundError:
        return
    
    print("\n" + "="*80)
    print("HALLUCINATION TYPE DIFFICULTY RANKING")
    print("="*80)
    
    hallucination_types = ['entity', 'relation', 'sentence', 'invented', 'subjective', 'unverifiable']
    
    type_stats = []
    for hal_type in hallucination_types:
        if hal_type in fn_df.columns:
            samples_with_type = (fn_df[hal_type] > 0).sum()
            if samples_with_type > 0:
                avg_score = fn_df[fn_df[hal_type] > 0]['attn_layer_21'].mean()
                type_stats.append({
                    'type': hal_type,
                    'fn_count': samples_with_type,
                    'avg_score': avg_score
                })
    
    # Sort by FN count (descending) - most problematic first
    type_stats.sort(key=lambda x: x['fn_count'], reverse=True)
    
    print("\nRanking (most problematic first):")
    print(f"{'Rank':<6} {'Type':<15} {'FN Count':<10} {'Avg Score':<10}")
    print("-"*50)
    for rank, stat in enumerate(type_stats, 1):
        print(f"{rank:<6} {stat['type'].upper():<15} {stat['fn_count']:<10} {stat['avg_score']:.4f}")
    
    return type_stats

def generate_summary_report(fn_csv='false_negatives_analysis.csv', 
                           fp_csv='false_positives_analysis.csv'):
    """Generate a comprehensive summary report"""
    print("\n" + "="*80)
    print("COMPREHENSIVE SUMMARY REPORT")
    print("="*80)
    
    try:
        fn_df = pd.read_csv(fn_csv)
        fp_df = pd.read_csv(fp_csv)
        
        total_errors = len(fn_df) + len(fp_df)
        
        print(f"\n1. ERROR OVERVIEW:")
        print(f"   Total Errors: {total_errors}")
        print(f"   - False Negatives (Missed): {len(fn_df)} ({len(fn_df)/total_errors*100:.1f}%)")
        print(f"   - False Positives (False Alarms): {len(fp_df)} ({len(fp_df)/total_errors*100:.1f}%)")
        
        print(f"\n2. MOST PROBLEMATIC HALLUCINATION TYPES:")
        hallucination_types = ['entity', 'relation', 'sentence', 'invented', 'subjective', 'unverifiable']
        type_counts = []
        for hal_type in hallucination_types:
            if hal_type in fn_df.columns:
                count = (fn_df[hal_type] > 0).sum()
                if count > 0:
                    type_counts.append((hal_type, count))
        
        type_counts.sort(key=lambda x: x[1], reverse=True)
        for hal_type, count in type_counts[:3]:
            print(f"   - {hal_type.upper()}: {count} missed samples")
        
        print(f"\n3. SCORE ANALYSIS:")
        if 'attn_layer_21' in fn_df.columns and 'attn_layer_21' in fp_df.columns:
            print(f"   FN avg score: {fn_df['attn_layer_21'].mean():.4f} (below threshold)")
            print(f"   FP avg score: {fp_df['attn_layer_21'].mean():.4f} (above threshold)")
            if 'threshold' in fn_df.columns:
                threshold = fn_df['threshold'].iloc[0]
                print(f"   Threshold: {threshold:.4f}")
        
        print(f"\n4. RECOMMENDATIONS:")
        if len(fn_df) > len(fp_df):
            print("   - Focus on improving RECALL (catching more hallucinations)")
            print("   - Consider lowering the threshold")
        else:
            print("   - Focus on improving PRECISION (reducing false alarms)")
            print("   - Consider raising the threshold")
        
        print("   - Investigate problematic hallucination types separately")
        print("   - Consider ensemble methods combining multiple layers")
        
    except FileNotFoundError:
        print("Error: CSV files not found. Please run the notebook first!")

def main():
    parser = argparse.ArgumentParser(description='Analyze hallucination detection errors')
    parser.add_argument('--fn-csv', default='false_negatives_analysis.csv',
                       help='Path to false negatives CSV')
    parser.add_argument('--fp-csv', default='false_positives_analysis.csv',
                       help='Path to false positives CSV')
    parser.add_argument('--examples', type=int, default=3,
                       help='Number of examples to show')
    parser.add_argument('--summary-only', action='store_true',
                       help='Show only summary report')
    
    args = parser.parse_args()
    
    if args.summary_only:
        generate_summary_report(args.fn_csv, args.fp_csv)
    else:
        # Full analysis
        fn_df = analyze_false_negatives(args.fn_csv)
        fp_df = analyze_false_positives(args.fp_csv)
        
        if fn_df is not None:
            show_examples(fn_df, "False Negatives", args.examples)
            compare_hallucination_types(args.fn_csv)
        
        if fp_df is not None:
            show_examples(fp_df, "False Positives", args.examples)
        
        generate_summary_report(args.fn_csv, args.fp_csv)
    
    print("\n" + "="*80)
    print("Analysis complete!")
    print("="*80)

if __name__ == "__main__":
    main()

