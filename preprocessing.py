import pandas as pd
from sklearn.model_selection import train_test_split

HTTPPARAMS_PATH = "Datasets/payload_full.csv"  
XSS_LARGE_PATH  = "Datasets/xss_dataset.csv"     
TRAIN_CSV       = "Datasets/train.csv"
TEST_CSV        = "Datasets/test.csv"
RANDOM_STATE    = 42
TEST_SIZE       = 0.2

TARGET_BENIGN = 15000
TARGET_XSS    = 15000

print("=" * 60)
print("DATA PREPROCESSING - SQLi/XSS 1D-CNN")
print("=" * 60)

print(f"\n[1/3] Loading {HTTPPARAMS_PATH}...")
http = pd.read_csv(HTTPPARAMS_PATH)
print(f"    Shape: {http.shape}")
print(f"    attack_type distribution:\n{http['attack_type'].value_counts()}")

label_map = {'norm': 0, 'sqli': 1, 'xss': 2}
http_clean = http[['payload', 'attack_type']].copy()
http_clean['label'] = http_clean['attack_type'].map(label_map)
before_drop = len(http_clean)
http_clean = http_clean.dropna(subset=['label'])
http_clean['label'] = http_clean['label'].astype(int)
dropped = before_drop - len(http_clean)
if dropped > 0:
    print(f"    Dropped {dropped} samples with unsupported attack_type (cmdi, path-traversal)")

print(f"    Cleaned: {len(http_clean)} samples")
print(f"    Label distribution:\n{http_clean['label'].value_counts().sort_index()}")

print(f"\n[2/3] Loading {XSS_LARGE_PATH}...")
xss = pd.read_csv(XSS_LARGE_PATH)
print(f"    Shape: {xss.shape}")
print(f"    Label distribution:\n{xss['Label'].value_counts()}")

benign = xss[xss['Label'] == 0]
attacks = xss[xss['Label'] == 1]      
print(f"    Available benign: {len(benign):,}")
print(f"    Available XSS attacks: {len(attacks):,}")

n_benign = min(TARGET_BENIGN, len(benign))
n_xss    = min(TARGET_XSS, len(attacks))

benign_sample = benign.sample(n=n_benign, random_state=RANDOM_STATE)
attack_sample = attacks.sample(n=n_xss, random_state=RANDOM_STATE)

print(f"    Sampled benign: {n_benign:,}")
print(f"    Sampled XSS:    {n_xss:,}")

xss_balanced = pd.concat([benign_sample, attack_sample], ignore_index=True)
xss_clean = xss_balanced[['Query', 'Label']].rename(columns={'Query': 'payload', 'Label': 'label'})
xss_clean['label'] = xss_clean['label'].map({0: 0, 1: 2})
print(f"    Balanced XSS: {len(xss_clean)} samples")
print(f"    Label distribution:\n{xss_clean['label'].value_counts().sort_index()}")

print("\n[3/3] Combining and splitting...")
combined = pd.concat([http_clean[['payload', 'label']], xss_clean], ignore_index=True)
combined = combined.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

print(f"    Combined: {len(combined)} samples")
print(f"    Class distribution:")
for cls, name in [(0, 'Benign'), (1, 'SQLi'), (2, 'XSS')]:
    count = (combined['label'] == cls).sum()
    print(f"      {name} ({cls}): {count:,}")

train, test = train_test_split(
    combined, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=combined['label']
)

train.to_csv(TRAIN_CSV, index=False)
test.to_csv(TEST_CSV, index=False)

print(f"\nSaved:")
print(f"  {TRAIN_CSV}: {len(train):,} samples")
print(f"  {TEST_CSV}:  {len(test):,} samples")
print("\nDone! Run 'python train.py' to train the model.")