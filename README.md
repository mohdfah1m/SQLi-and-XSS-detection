# SQLi/XSS Payload Classifier

Character-level 1D-CNN for detecting SQL Injection and XSS payloads. Built with PyTorch + Streamlit.

## Quick Start
```bash
conda create -n sqli-xss python=3.11 -y
conda activate sqli-xss
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
conda install pandas scikit-learn matplotlib seaborn streamlit plotly -c conda-forge -y
streamlit run app.py
```

## Data
- **HttpParams** (31k): `attack_type` → norm/sqli/xss
- **XSS Large** (1.8M): balanced to 15k benign + 15k XSS
- Combined → 60k samples, 3 classes, 80/20 split

## Model
- Char-level 1D-CNN: Embedding(64) → Multi-kernel Conv1D(3,5,7,9) → GlobalMaxPool → Dense(128) → 3-class Softmax
- ~270k params, AdamW, weighted CE, early stopping

## Results (Test)
| Class | F1 |
|-------|----|
| Benign | 99.81% |
| SQLi | 99.93% |
| XSS | 99.63% |
| **Macro** | **99.79%** |

## Files
```
app.py              # Streamlit UI
train.py            # Training + inference
preprocessing.py    # Data prep
best_1dcnn_model.pt # Trained weights
char_vocab.pkl      # Vocabulary
train.csv / test.csv# Splits
```

## Team
Prajwal C V, Mohammed Fahim, Monish M  
BMS College of Engineering — 2026-27
