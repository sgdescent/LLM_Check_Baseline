# Quick Start Guide - Hallucination Detection Analysis

## TL;DR

**What**: Analyze LLM hallucination detection using internal model states  
**Dataset**: 500 samples (250 hallucinated, 250 clean)  
**Best Method**: Layer 21 Attention (AUROC ~0.72, Accuracy ~68%)  
**Output**: CSV files with false positives/negatives + visualizations

---

## Run the Analysis (3 Steps)

### 1. Ensure you have the data:
```bash
ls data/scores_fava_annot_llama_500samp.pkl
ls annotations.json
```

### 2. Run the notebook:
```bash
cd /home/sakshamg/LLM_Check_Hallucination_Detection
jupyter notebook check_scores_fava_annotated.ipynb
```

### 3. Check outputs:
```bash
# CSV files
ls -lh false_*.csv

# Visualizations
ls -lh plots/
```

---

## What You'll Get

### 📊 Visualizations:
- `plots/score_distribution_by_prediction_type.png` - Score distributions for TP/TN/FP/FN
- `plots/hallucination_type_comparison_TP_vs_FN.png` - Which types are detected vs missed
- `plots/llama_hidden_fava.png` - Layer-wise performance

### 📄 CSV Files:
- `false_negatives_analysis.csv` - Hallucinations the model **missed**
- `false_positives_analysis.csv` - Clean text **incorrectly flagged**

### 📈 Key Metrics Printed:
- Confusion Matrix (TP, TN, FP, FN)
- Accuracy, Precision, Recall, F1
- Hallucination type breakdown
- Statistical comparisons

---

## Quick Analysis Commands

### Load and explore FN:
```python
import pandas as pd

fn = pd.read_csv('false_negatives_analysis.csv')

# See what types were missed
print(fn[['entity', 'relation', 'subjective', 'unverifiable']].sum())

# Samples closest to being detected (highest scores)
print(fn.nlargest(5, 'attn_layer_21')[['subject', 'attn_layer_21', 'threshold']])

# By dataset
print(fn['dataset'].value_counts())
```

### Load and explore FP:
```python
fp = pd.read_csv('false_positives_analysis.csv')

# What caused false alarms?
print(fp[['dataset', 'model', 'attn_layer_21']].describe())

# Examples
print(fp[['prompt', 'output']].head(3))
```

---

## Understanding the Results

### Hallucination Types (6 types):
1. **entity** - Wrong names, numbers, places
2. **relation** - Incorrect relationships
3. **sentence** - Fabricated sentences
4. **invented** - Completely made-up info
5. **subjective** - Opinions as facts
6. **unverifiable** - Unprovable claims

### Performance (~68% accuracy):
```
              Predicted
              Hal | Clean
Actual Hal    TP  |  FN     ← FN = Missed hallucinations
Actual Clean  FP  |  TN     ← FP = False alarms
```

### What the scores mean:
- **High score** (> threshold): Model predicts hallucination
- **Low score** (< threshold): Model predicts clean text
- **Threshold**: Optimal cutoff point (~0.XX, calculated via ROC)

---

## Common Questions

### Q: Which layer is best?
**A**: Layer 21 attention (AUROC ~0.72)

### Q: Can I improve performance?
**A**: Yes! Try:
- Ensemble multiple layers
- Combine with logit entropy
- Add external fact-checking
- Tune threshold per hallucination type

### Q: Why are some hallucinations missed?
**A**: Model struggles with:
- Subjective statements
- Subtle relation errors
- Unverifiable claims  
→ Check `false_negatives_analysis.csv` for patterns

### Q: What causes false positives?
**A**: Complex/technical text may trigger high uncertainty even when correct  
→ Check `false_positives_analysis.csv` for examples

---

## File Structure

```
LLM_Check_Hallucination_Detection/
├── check_scores_fava_annotated.ipynb  ← Main analysis notebook
├── annotations.json                    ← Full dataset (3,683 samples)
├── data/
│   └── scores_fava_annot_llama_500samp.pkl  ← Pre-computed scores
├── plots/                              ← Output visualizations
│   ├── score_distribution_by_prediction_type.png
│   ├── hallucination_type_comparison_TP_vs_FN.png
│   └── llama_hidden_fava.png
├── false_negatives_analysis.csv        ← Missed hallucinations
├── false_positives_analysis.csv        ← False alarms
├── ANALYSIS_SUMMARY.md                 ← Detailed explanation
└── QUICK_START.md                      ← This file
```

---

## Key Findings Summary

### ✅ What Works Well:
- Layer 19-23 attention is effective (~70% AUROC)
- Good at detecting entity errors and invented info
- Training-free (no fine-tuning needed!)

### ⚠️ Limitations:
- Struggles with subjective/unverifiable claims
- ~30% of hallucinations still missed (FN)
- ~30% false alarm rate (FP)

### 🎯 Best Use Cases:
- Quick hallucination screening
- Flagging suspicious outputs for human review
- Analyzing model behavior on specific topics

---

## Next Steps

1. ✅ Run the notebook
2. 📊 Review the plots
3. 📄 Analyze the CSV files
4. 🔍 Identify patterns in failures
5. 🚀 Improve the method (ensemble, external knowledge, etc.)

---

## Need More Details?

- **Full explanation**: See `ANALYSIS_SUMMARY.md`
- **Paper**: `Hallucination_Detection_NeurIPS_24.pdf`
- **Code details**: Comments in `check_scores_fava_annotated.ipynb`

---

## Troubleshooting

### Missing pickle file?
```bash
# Check if it exists
ls data/scores_fava_annot_llama_500samp.pkl

# If missing, you need to run the score generation:
python run_detection_combined.py --dataset fava_annot --model llama
```

### Import errors?
```bash
pip install numpy pandas matplotlib scikit-learn beautifulsoup4 scipy
```

### Jupyter not found?
```bash
pip install jupyter
```

---

**Ready to start?** Open the notebook and run all cells! 🚀

