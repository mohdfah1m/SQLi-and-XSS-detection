# SQLi/XSS Payload Classifier — Character-Level 1D-CNN

> **BMS College of Engineering, Bengaluru**  
> Deep Learning Laboratory (24AM5PCDEL) — A.Y. 2026-27  
> Team: Prajwal C V (1BM24AI113), Mohammed Fahim (1BM24AI088), Monish M (1BM24AI090)  
> Faculty In-Charge: Prof. Ambika P R

---

## 📋 Project Overview

This project implements a **character-level 1D Convolutional Neural Network** for three-class classification of web input payloads:

| Class | Label | Description |
|-------|-------|-------------|
| **Benign** | 0 | Normal/legitimate user input |
| **SQLi** | 1 | SQL Injection attacks |
| **XSS** | 2 | Cross-Site Scripting attacks |

The model learns local character n-gram patterns directly from raw payload strings — no manual feature engineering required.

---

## 🏗️ Architecture (per Low Level Design)

```
Input Payload (length L)
        │
        ▼
Character Encoding ──► Integer Sequence (L,)
        │
        ▼
Embedding Layer ──► (L, d)  [d = embedding_dim]
        │
        ▼
┌─────────────────────────────────────┐
│  Conv1D Branches (multi-kernel)     │
│  Kernel sizes: 3, 5, 7, 9           │
│  Each: Conv1D → ReLU → GlobalMaxPool│
└─────────────────────────────────────┘
        │
        ▼
Concatenation ──► (F × num_kernels,)
        │
        ▼
Dense → ReLU → Dropout
        │
        ▼
Output Dense + Softmax ──► Probabilities [Benign, SQLi, XSS]
```

**Key Design Choices:**
- **Multi-kernel Conv1D**: Captures attack patterns of varying lengths (e.g., `'--` = 2 chars, `<script>` = 7 chars, `UNION SELECT` = longer)
- **Character-level**: Robust to encoding, obfuscation, and novel payload variations
- **Global Max Pooling**: Translation-invariant pattern detection
- **Weighted CrossEntropy**: Handles class imbalance

---

## 📊 Datasets

| Dataset | Source | Used? | Notes |
|---------|--------|-------|-------|
| **HttpParams** | GitHub (MIT) | ✅ Yes | Raw payloads + `attack_type` (norm/sqli/xss) — **ground truth** |
| **SQL Injection Attack** | Mendeley Data (CC BY 4.0) | ❌ No | **Only engineered features** — no raw payload column |
| **Large-Scale XSS** | Mendeley Data (CC BY 4.0) | ✅ Yes | `Query` + `Label` (0=benign, 1=xss) — heavily imbalanced |

**Combined Training Data**: ~55–60k samples (stratified across 3 classes)

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Datasets
Place your raw CSV files in the project root:
- `httpparams.csv` — HttpParams dataset
- `xss_large.csv` — Large-Scale XSS dataset

Then run:
```bash
python prepare_data.py
```
This creates `train.csv` and `test.csv` with standardized labels.

### 3. Train the Model
```bash
python sqli_xss_1dcnn.py
```
Outputs:
- `best_1dcnn_model.pt` — Best model checkpoint
- `char_vocab.pkl` — Character vocabulary
- `model_config.json` — Hyperparameters
- `training_curves.png` — Accuracy/loss plots
- `confusion_matrix.png` — Test set confusion matrix

### 4. Run Inference App
```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
.
├── prepare_data.py          # Dataset combination & preprocessing
├── sqli_xss_1dcnn.py        # Model, training, evaluation (main module)
├── app.py                   # Streamlit inference interface
├── requirements.txt         # Python dependencies
├── README.md                # This file
│
├── train.csv                # Generated (train split)
├── test.csv                 # Generated (test split)
├── best_1dcnn_model.pt      # Generated (best checkpoint)
├── char_vocab.pkl           # Generated (vocabulary)
├── model_config.json        # Generated (config)
├── training_curves.png      # Generated
└── confusion_matrix.png     # Generated
```

---

## 🔧 Configuration (config dict in `sqli_xss_1dcnn.py`)

```python
CONFIG = {
    # Data
    'max_seq_length': 200,      # Truncate/pad payloads
    'min_char_freq': 2,         # Vocab min frequency
    'test_size': 0.2,           # Test split
    'val_size': 0.1,            # Val split (from train)
    
    # Model
    'embedding_dim': 64,
    'num_filters': 128,
    'kernel_sizes': [3, 5, 7, 9],
    'hidden_dim': 128,
    'dropout_rate': 0.5,
    'num_classes': 3,
    
    # Training
    'batch_size': 64,
    'learning_rate': 1e-3,
    'epochs': 50,
    'early_stopping_patience': 7,
    'weight_decay': 1e-4,
}
```

---

## 🧪 Evaluation Metrics (per Review 1)

| Metric | Purpose |
|--------|---------|
| **Accuracy** | Overall correctness |
| **Precision (per class)** | False alarm rate (benign flagged as attack) |
| **Recall (per class)** | Missed attack detection |
| **F1-Score (macro)** | Balanced measure for imbalanced classes |
| **Confusion Matrix** | Class-wise error analysis |

---

## 💡 Usage Examples

### Python API
```python
from sqli_xss_1dcnn import PayloadClassifier

classifier = PayloadClassifier('best_1dcnn_model.pt')

# Single prediction
result = classifier.predict("' OR 1=1 --")
# {'predicted_class': 'SQLi', 'confidence': 0.987, 
#  'probabilities': {'Benign': 0.001, 'SQLi': 0.987, 'XSS': 0.012}}

# Batch prediction
results = classifier.predict_batch([
    "normal input",
    "<script>alert(1)</script>",
    "admin'--"
])
```

### Streamlit App
```bash
streamlit run app.py
```
Features:
- Single payload classification with probability bars
- Batch classification via text area or CSV upload
- Download results as CSV
- Model architecture visualization

---

## 📈 Expected Performance

| Class | Typical Recall | Typical Precision |
|-------|----------------|-------------------|
| Benign | >95% | >90% |
| SQLi | >90% | >85% |
| XSS | >88% | >85% |

*Actual results depend on dataset quality, split, and hyperparameters.*

---

## 🎯 Design References

1. **Review 1 (Project Spec)**: Character-level 1D-CNN, PyTorch, 3-class, Streamlit demo
2. **Deep Learning Manual (Lab Programs)**:
   - Program 3: MLP with backpropagation (TensorFlow/Keras style)
   - Program 5: Dropout, Gradient Clipping, Early Stopping
   - Program 7: CNN on MNIST (Conv2D → Pool → Dense pattern)
   - Program 8: RNN/LSTM for sequences (Embedding → Recurrent → Dense)

---

## ⚠️ Limitations & Future Work

- **SQLi Attack Dataset unused**: No raw payloads — cannot contribute to character-level model
- **Generalization**: Evaluate on held-out sources/templates (per Review 1)
- **Adversarial robustness**: Test against obfuscated/encoded payloads
- **Explainability**: Integrate attention/gradient-based saliency maps

---

## 📄 License

Academic project — BMS College of Engineering, 2026-27.  
Datasets used under their respective licenses (MIT, CC BY 4.0).

---

## 👥 Team

| Name | USN | Role |
|------|-----|------|
| Prajwal C V | 1BM24AI113 | Team Lead |
| Mohammed Fahim | 1BM24AI088 | Model Development |
| Monish M | 1BM24AI090 | Data & Evaluation |

**Faculty Guide**: Prof. Ambika P R, Dept. of Machine Learning