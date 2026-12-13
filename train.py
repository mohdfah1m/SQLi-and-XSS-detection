import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.utils.rnn import pad_sequence

# ================================================================================
# SECTION 1: REPRODUCIBILITY & CONFIGURATION
# ================================================================================

def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)


CONFIG = {
    'max_seq_length': 200,      
    'min_char_freq': 2,         
    'test_size': 0.2,         
    'val_size': 0.1,            
    'random_state': 42,
    
    'embedding_dim': 64,        
    'num_filters': 128,         
    'kernel_sizes': [3, 5, 7, 9],  
    'hidden_dim': 128,          
    'dropout_rate': 0.5,        
    'num_classes': 3,          
    
    'batch_size': 64,
    'learning_rate': 1e-3,
    'epochs': 50,
    'early_stopping_patience': 7,
    'weight_decay': 1e-4,
    
    'model_save_path': 'best_1dcnn_model.pt',
    'vocab_save_path': 'char_vocab.pkl',
    'config_save_path': 'model_config.json',
    'train_csv': 'Datasets/train.csv',
    'test_csv': 'Datasets/test.csv',
}

CLASS_NAMES = ['Benign', 'SQLi', 'XSS']
CLASS_MAP = {'Benign': 0, 'SQLi': 1, 'XSS': 2}


# ================================================================================
# SECTION 2: CHARACTER-LEVEL VOCABULARY & ENCODING
# ================================================================================

class CharVocabulary:
    
    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.char2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2char = {0: '<PAD>', 1: '<UNK>'}
        self.fitted = False
    
    def fit(self, texts: list):
        char_counts = Counter()
        for text in texts:
            char_counts.update(text)
        
        for char, count in char_counts.items():
            if count >= self.min_freq:
                idx = len(self.char2idx)
                self.char2idx[char] = idx
                self.idx2char[idx] = char
        
        self.fitted = True
        print(f"Vocabulary built: {len(self.char2idx)} tokens (including <PAD>, <UNK>)")
        return self
    
    def encode(self, text: str, max_len: int) -> list:
        if not self.fitted:
            raise ValueError("Vocabulary not fitted. Call fit() first.")
        
        indices = [self.char2idx.get(c, 1) for c in text] 
        
        if len(indices) >= max_len:
            return indices[:max_len]
        else:
            return indices + [0] * (max_len - len(indices))  
    
    def encode_batch(self, texts: list, max_len: int) -> np.ndarray:
        return np.array([self.encode(t, max_len) for t in texts])
    
    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump({
                'char2idx': self.char2idx,
                'idx2char': self.idx2char,
                'min_freq': self.min_freq
            }, f)
    
    @classmethod
    def load(cls, path: str):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        vocab = cls(min_freq=data['min_freq'])
        vocab.char2idx = data['char2idx']
        vocab.idx2char = data['idx2char']
        vocab.fitted = True
        return vocab
    
    def __len__(self):
        return len(self.char2idx)


# ================================================================================
# SECTION 3: 1D-CNN MODEL ARCHITECTURE
# ================================================================================

class CharCNN1D(nn.Module):
    def __init__(self, vocab_size: int, config: dict):
        super().__init__()
        self.config = config
        
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=config['embedding_dim'],
            padding_idx=0  
        )
        
        self.conv_branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(
                    in_channels=config['embedding_dim'],
                    out_channels=config['num_filters'],
                    kernel_size=k,
                    padding=k // 2 
                ),
                nn.ReLU(),
                nn.AdaptiveMaxPool1d(1)  
            )
            for k in config['kernel_sizes']
        ])
        
        concat_dim = config['num_filters'] * len(config['kernel_sizes'])
        
        self.classifier = nn.Sequential(
            nn.Linear(concat_dim, config['hidden_dim']),
            nn.ReLU(),
            nn.Dropout(config['dropout_rate']),
            nn.Linear(config['hidden_dim'], config['num_classes'])
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.01)
                with torch.no_grad():
                    module.weight[0].fill_(0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)         
        x = x.permute(0, 2, 1)        
        
        conv_outputs = []
        for conv_branch in self.conv_branches:
            out = conv_branch(x)     
            out = out.squeeze(-1)     
            conv_outputs.append(out)
        
        x = torch.cat(conv_outputs, dim=1) 
        logits = self.classifier(x)   
        return logits


# ================================================================================
# SECTION 4: DATA PREPROCESSING & LOADING
# ================================================================================

def load_and_prepare_data(train_csv: str, test_csv: str, config: dict):
    print("=" * 70)
    print("LOADING AND PREPARING DATA")
    print("=" * 70)
    
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    
    print(f"Train samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")
    print(f"Train class distribution:\n{train_df['label'].value_counts().sort_index()}")
    print(f"Test class distribution:\n{test_df['label'].value_counts().sort_index()}")
    
    vocab = CharVocabulary(min_freq=config['min_char_freq'])
    vocab.fit(train_df['payload'].astype(str).tolist())
    
    X_train = vocab.encode_batch(train_df['payload'].astype(str).tolist(), config['max_seq_length'])
    X_test = vocab.encode_batch(test_df['payload'].astype(str).tolist(), config['max_seq_length'])
    y_train = train_df['label'].values
    y_test = test_df['label'].values
    
    print(f"\nEncoded shapes: X_train={X_train.shape}, X_test={X_test.shape}")
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=config['val_size'],
        random_state=config['random_state'],
        stratify=y_train
    )
    print(f"Validation split: X_train={X_train.shape}, X_val={X_val.shape}")
    
    # Use .copy() to avoid "non-writable array" warning
    train_dataset = TensorDataset(
        torch.LongTensor(X_train.copy()), torch.LongTensor(y_train.copy())
    )
    val_dataset = TensorDataset(
        torch.LongTensor(X_val.copy()), torch.LongTensor(y_val.copy())
    )
    test_dataset = TensorDataset(
        torch.LongTensor(X_test.copy()), torch.LongTensor(y_test.copy())
    )
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False)
    
    return train_loader, val_loader, test_loader, vocab, (X_test, y_test)


# ================================================================================
# SECTION 5: TRAINING & EVALUATION UTILITIES
# ================================================================================

def compute_class_weights(y_train: np.ndarray, num_classes: int) -> torch.Tensor:
    class_counts = np.bincount(y_train, minlength=num_classes)
    total = len(y_train)
    weights = total / (num_classes * class_counts)
    return torch.FloatTensor(weights)


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item() * inputs.size(0)
        _, predicted = logits.max(1)
        correct += predicted.eq(targets).sum().item()
        total += targets.size(0)
    
    avg_loss = total_loss / total
    accuracy = 100. * correct / total
    return avg_loss, accuracy


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            loss = criterion(logits, targets)
            
            total_loss += loss.item() * inputs.size(0)
            _, predicted = logits.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    avg_loss = total_loss / total
    accuracy = 100. * correct / total
    return avg_loss, accuracy, np.array(all_preds), np.array(all_targets)


def plot_training_history(history: dict, save_path: str = 'training_curves.png'):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(history['train_acc'], label='Train Accuracy', marker='o', markersize=3)
    axes[0].plot(history['val_acc'], label='Validation Accuracy', marker='s', markersize=3)
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history['train_loss'], label='Train Loss', marker='o', markersize=3)
    axes[1].plot(history['val_loss'], label='Validation Loss', marker='s', markersize=3)
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Training curves saved to {save_path}")


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: list, save_path: str = 'confusion_matrix.png'):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f'{cm[i, j]}\n({cm_norm[i, j]:.1%})'
    
    sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title('Confusion Matrix (Test Set)')
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Confusion matrix saved to {save_path}")


def print_detailed_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list):
    print("\n" + "=" * 70)
    print("DETAILED EVALUATION METRICS (Test Set)")
    print("=" * 70)
    
    acc = accuracy_score(y_true, y_pred)
    print(f"\nOverall Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    
    precision = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    print(f"\n{'Class':<12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    print("-" * 55)
    for i, name in enumerate(class_names):
        support = np.sum(y_true == i)
        print(f"{name:<12} {precision[i]:>10.4f} {recall[i]:>10.4f} {f1[i]:>10.4f} {support:>10}")
    
    print("-" * 55)
    print(f"{'Macro Avg':<12} {precision.mean():>10.4f} {recall.mean():>10.4f} {f1.mean():>10.4f} {len(y_true):>10}")
    
    p_w = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    r_w = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_w = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    print(f"{'Weighted Avg':<12} {p_w:>10.4f} {r_w:>10.4f} {f1_w:>10.4f} {len(y_true):>10}")
    
    print("\nFull Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))


# ================================================================================
# SECTION 6: MAIN TRAINING PIPELINE
# ================================================================================

def train_model(config: dict):
    print("=" * 70)
    print("1D-CNN TRAINING PIPELINE - SQLi/XSS Detection")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    train_loader, val_loader, test_loader, vocab, (X_test, y_test) = \
        load_and_prepare_data(config['train_csv'], config['test_csv'], config)
    
    model = CharCNN1D(vocab_size=len(vocab), config=config).to(device)
    print(f"\nModel initialized:")
    print(f"  Vocabulary size: {len(vocab)}")
    print(f"  Embedding dim: {config['embedding_dim']}")
    print(f"  Num filters: {config['num_filters']}")
    print(f"  Kernel sizes: {config['kernel_sizes']}")
    print(f"  Hidden dim: {config['hidden_dim']}")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Fixed: directly access the labels tensor from dataset
    train_labels = train_loader.dataset.tensors[1].numpy()
    class_weights = compute_class_weights(train_labels, config['num_classes']).to(device)
    print(f"\nClass weights: {class_weights.cpu().numpy()}")
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3, verbose=True
    )
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    best_val_acc = 0
    patience_counter = 0
    best_model_state = None
    
    print("\n" + "=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)
    
    for epoch in range(1, config['epochs'] + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        
        scheduler.step(val_acc)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch:3d}/{config['epochs']} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
              f"LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_model_state = model.state_dict().copy()
            torch.save({
                'model_state_dict': best_model_state,
                'vocab': vocab,
                'config': config,
                'epoch': epoch,
                'val_acc': val_acc,
            }, config['model_save_path'])
            print(f"  >>> New best model saved (Val Acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
            if patience_counter >= config['early_stopping_patience']:
                print(f"\nEarly stopping triggered after {epoch} epochs (patience={config['early_stopping_patience']})")
                break
    
    checkpoint = torch.load(config['model_save_path'], map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"\nBest model restored from epoch {checkpoint['epoch']} (Val Acc: {checkpoint['val_acc']:.2f}%)")
    
    print("\n" + "=" * 70)
    print("FINAL EVALUATION ON TEST SET")
    print("=" * 70)
    
    test_loss, test_acc, y_pred, y_true = evaluate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.2f}%")
    
    print_detailed_metrics(y_true, y_pred, CLASS_NAMES)
    
    plot_training_history(history)
    plot_confusion_matrix(y_true, y_pred, CLASS_NAMES)
    
    vocab.save(config['vocab_save_path'])
    with open(config['config_save_path'], 'w') as f:
        json.dump(config, f, indent=2)
    print(f"\nVocabulary saved to {config['vocab_save_path']}")
    print(f"Config saved to {config['config_save_path']}")
    
    return model, vocab, history


# ================================================================================
# SECTION 7: INFERENCE PIPELINE (for Streamlit application)
# ================================================================================

class PayloadClassifier:
    def __init__(self, model_path: str, device: str = None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.config = checkpoint['config']
        self.vocab = checkpoint['vocab']
        
        self.model = CharCNN1D(vocab_size=len(self.vocab), config=self.config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Model loaded from {model_path}")
        print(f"  Epoch: {checkpoint.get('epoch', 'unknown')}")
        print(f"  Val Acc: {checkpoint.get('val_acc', 'unknown'):.2f}%")
    
    def predict(self, payload: str) -> dict:
        encoded = self.vocab.encode(payload, self.config['max_seq_length'])
        input_tensor = torch.LongTensor([encoded]).to(self.device)
        
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred_idx = int(np.argmax(probs))
        
        return {
            'predicted_class': CLASS_NAMES[pred_idx],
            'confidence': float(probs[pred_idx]),
            'probabilities': {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
        }
    
    def predict_batch(self, payloads: list) -> list:
        encoded = self.vocab.encode_batch(payloads, self.config['max_seq_length'])
        input_tensor = torch.LongTensor(encoded).to(self.device)
        
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
        
        results = []
        for i, pred_idx in enumerate(preds):
            results.append({
                'predicted_class': CLASS_NAMES[pred_idx],
                'confidence': float(probs[i, pred_idx]),
                'probabilities': {CLASS_NAMES[j]: float(probs[i, j]) for j in range(len(CLASS_NAMES))}
            })
        return results


# ================================================================================
# SECTION 8: MAIN ENTRY POINT
# ================================================================================

if __name__ == '__main__':
    if not os.path.exists(CONFIG['train_csv']) or not os.path.exists(CONFIG['test_csv']):
        print(f"ERROR: Train/test CSV files not found!")
        print(f"Expected: {CONFIG['train_csv']}, {CONFIG['test_csv']}")
        print("Please run the data preprocessing script first to generate these files.")
        exit(1)
    
    model, vocab, history = train_model(CONFIG)
    
    print("\n" + "=" * 70)
    print("INFERENCE DEMO")
    print("=" * 70)
    
    classifier = PayloadClassifier(CONFIG['model_save_path'])
    
    test_payloads = [
        "normal user input",
        "' OR 1=1 --",
        "<script>alert('xss')</script>",
        "admin'--",
        "SELECT * FROM users WHERE id=1",
        "<img src=x onerror=alert(1)>",
        "legitimate search query",
        "' UNION SELECT NULL,NULL,NULL--",
    ]
    
    print(f"\n{'Payload':<40} {'Prediction':<10} {'Confidence':>10}")
    print("-" * 65)
    for payload in test_payloads:
        result = classifier.predict(payload)
        print(f"{payload:<40} {result['predicted_class']:<10} {result['confidence']:>10.4f}")
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE - MODEL READY FOR DEPLOYMENT")
    print("=" * 70)
    print(f"Model saved to: {CONFIG['model_save_path']}")
    print(f"Vocabulary saved to: {CONFIG['vocab_save_path']}")
    print(f"Config saved to: {CONFIG['config_save_path']}")
    print("\nTo use in Streamlit app:")
    print("  from train import PayloadClassifier")
    print("  classifier = PayloadClassifier('best_1dcnn_model.pt')")
    print("  result = classifier.predict(user_input)")