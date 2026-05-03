[novozymes_enzyme_stability_prediction_readme.md](https://github.com/user-attachments/files/27316825/novozymes_enzyme_stability_prediction_readme.md)

# 🧬 Novozymes Enzyme Stability Prediction — ML + Bioinformatics Pipeline

## Overview
This project tackles the Novozymes Enzyme Stability Prediction Kaggle challenge:  
predicting **protein thermal stability (Tm)** from amino acid sequences and environmental conditions (pH).

Unlike standard regression problems, the evaluation is based on **Spearman correlation**, meaning the goal is to correctly **rank proteins by stability**, not just predict exact values.

---

## Problem Statement

Given:
- Protein sequence  
- pH condition  

Predict:
- **Melting temperature (Tm)**

### Key Challenge
- Protein sequences are **high-dimensional biological data**
- Small mutations can significantly affect stability
- Evaluation metric emphasizes **ranking, not absolute prediction**

---

## Approach

### 1. Feature Engineering (Bioinformatics-driven)

Instead of treating sequences as raw strings, we extract:

- **Amino acid composition**
- **Physicochemical properties**
  - Hydrophobicity
  - Polarity
  - Charge
- **Sequence length**

This bridges **biological understanding + ML**

---

### 2. Model

We use:
- **LightGBM Regressor**

Why?
- Handles tabular + engineered features efficiently  
- Captures nonlinear relationships  
- Fast and scalable  

---

### 3. Cross Validation

- 5-Fold KFold CV
- Out-of-fold predictions used for evaluation

---

### 4. Evaluation Metric

We optimize for:

- **Spearman Correlation**

This ensures:
> Correct ranking of protein stability instead of exact value prediction

---

### 5. Protein Embeddings

we will integrate embeddings from:
- **ESM-2 (protein language model)**

These embeddings:
- Capture structural and evolutionary patterns  
- Significantly improve performance  

---

## Project Structure

```
.
├── NovoUpdates.ipynb        # Main notebook (updated pipeline)
├── train.csv
├── test.csv
├── submission.csv
└── README.md
```

---

## ⚙️ Installation

```bash
pip install numpy pandas scikit-learn lightgbm scipy transformers torch
```

---

## ▶️ How to Run

1. Clone the repo
```bash
git clone https://github.com/Ayan-creativ/Small-Machine-Learning.git
cd Small-Machine-Learning
```

2. Run the notebook:
```bash
jupyter notebook NovoUpdates.ipynb
```

3. Generate submission:
```bash
submission.csv
```

---

## 📈 Results

| Model | Features | Score (Spearman) |
|------|--------|----------------|
| Baseline (old) | Minimal | Low |
| Updated Pipeline | Bio features + LGBM | Improved |
| + ESM Embeddings | Deep features | Significant boost |

---

## Key Learnings

- Protein sequences require **domain-aware feature engineering**
- Optimizing the **correct metric** is critical
- Embeddings from protein language models are **game-changing**
- Combining **bioinformatics + ML** yields strong performance

---

## Future Improvements

- Graph Neural Networks (GNNs) on protein structures  
- AlphaFold structural features  
- Ensemble models  
- Rank-based loss optimization  

---

## Author

**Ayan**  
Bioinformatics | Machine Learning | Computational Biology  

---

## Why this project matters

This project reflects the transition from:
> “Applying ML on data”  

to  
> “Solving biological problems using ML + domain knowledge”

