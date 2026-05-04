"""
download_dataset.py
-------------------
Downloads the Fake Job Postings dataset from Kaggle using kagglehub
and copies it to the correct project location automatically.

Run this once:
    python download_dataset.py
"""

import os
import shutil
import sys

# ── Step 1: Install kagglehub if not already installed ────────────────────────
try:
    import kagglehub
except ImportError:
    print("[INFO] Installing kagglehub...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "kagglehub"])
    import kagglehub

# ── Step 2: Download the dataset ──────────────────────────────────────────────
print("[INFO] Downloading dataset from Kaggle...")
print("[INFO] This may take a minute on first run...\n")

try:
    path = kagglehub.dataset_download("shivamb/real-or-fake-fake-jobposting-prediction")
    print(f"\n[INFO] Downloaded to: {path}")
except Exception as e:
    print(f"\n[ERROR] Download failed: {e}")
    print("\nIf you see an authentication error, do this:")
    print("  1. Go to https://www.kaggle.com → Account → API → Create New Token")
    print("  2. This downloads a kaggle.json file")
    print("  3. Place it at: C:\\Users\\Dell\\.kaggle\\kaggle.json")
    print("  4. Run this script again")
    sys.exit(1)

# ── Step 3: Find the CSV file in the downloaded folder ────────────────────────
csv_file = None
for root, dirs, files in os.walk(path):
    for f in files:
        if f.endswith(".csv"):
            csv_file = os.path.join(root, f)
            break

if not csv_file:
    print("[ERROR] No CSV file found in downloaded dataset.")
    sys.exit(1)

print(f"[INFO] Found CSV: {csv_file}")

# ── Step 4: Copy to project location ──────────────────────────────────────────
dest = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "data", "raw", "job_dataset.csv")

os.makedirs(os.path.dirname(dest), exist_ok=True)
shutil.copy2(csv_file, dest)

# ── Step 5: Verify ────────────────────────────────────────────────────────────
size = os.path.getsize(dest)
print(f"\n[SUCCESS] Dataset copied to: {dest}")
print(f"[INFO]    File size: {size / 1024 / 1024:.1f} MB")

# Quick preview
try:
    import pandas as pd
    df = pd.read_csv(dest)
    print(f"[INFO]    Rows: {len(df):,}  |  Columns: {list(df.columns)}")
    real = (df['fraudulent'] == 0).sum()
    fake = (df['fraudulent'] == 1).sum()
    print(f"[INFO]    Real jobs: {real:,}  |  Fake jobs: {fake:,}")
except Exception:
    pass

print("\n[DONE] Now run:  python main.py")
