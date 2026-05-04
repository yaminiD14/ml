"""
config.py
---------
Central configuration file — the single source of truth for the entire
Fake Job Posting Detection System.

All file paths, column names, and model parameters live here.
If you move a file or want to change a setting, edit only this file.
"""

import os

# ── Base directories ──────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))  # project root folder
DATA_DIR   = os.path.join(BASE_DIR, "data")              # all data files
MODEL_DIR  = os.path.join(BASE_DIR, "models")            # saved .pkl files
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")           # reports and plots

# ── Dataset paths ─────────────────────────────────────────────────────────────
RAW_DATA_PATH     = os.path.join(DATA_DIR, "raw",       "job_dataset.csv")
CLEANED_DATA_PATH = os.path.join(DATA_DIR, "processed", "cleaned_data.csv")

# ── Saved model / vectorizer paths ───────────────────────────────────────────
MODEL_PATH      = os.path.join(MODEL_DIR, "naive_bayes_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")

# ── Output file paths ─────────────────────────────────────────────────────────
REPORT_PATH           = os.path.join(OUTPUT_DIR, "classification_report.txt")
CONFUSION_MATRIX_PATH = os.path.join(OUTPUT_DIR, "confusion_matrix.png")

# ── Dataset column names ──────────────────────────────────────────────────────
# These are the text columns in your CSV that will be combined into one
# 'text' field for the model.  Order matters — title carries the most signal
# so it goes first.
TEXT_COLUMNS = [
    "title",
    "description",
    "requirements",
    "company_profile",
    "benefits",
]

TEXT_COLUMN  = "text"        # name of the combined column created at runtime
LABEL_COLUMN = "fraudulent"  # target column: 0 = real job, 1 = fake job

# ── TF-IDF vectorizer settings ────────────────────────────────────────────────
# MAX_FEATURES : keep the top N words ranked by TF-IDF score.
#   50,000 is large enough to capture rare fraud-signal words without
#   being too slow.
MAX_FEATURES = 50_000

# MIN_DF : ignore words that appear in fewer than this many documents.
#   Filters out typos and one-off tokens that add noise.
MIN_DF = 3

# MAX_DF : ignore words that appear in more than this fraction of documents.
#   0.95 removes near-universal words not caught by the stopword list.
MAX_DF = 0.95

# NGRAM_RANGE : (1, 2) means use single words AND two-word phrases (bigrams).
#   Bigrams like "work from home" or "no experience" are strong fraud signals.
NGRAM_RANGE = (1, 2)

# ── Naive Bayes settings ──────────────────────────────────────────────────────
# NB_ALPHA : Laplace smoothing parameter.
#   Prevents zero-probability for words the model never saw during training.
#   tune_alpha() in model_training.py finds the best value automatically.
#   This default is used only if you skip tuning.
NB_ALPHA = 0.1

# NB_ALPHA_CANDIDATES : values tried during cross-validation tuning.
#   Smaller alpha = less smoothing = model trusts training data more.
NB_ALPHA_CANDIDATES = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]

# ── Train / test split ────────────────────────────────────────────────────────
TEST_SIZE    = 0.2   # 20% of data held out for testing
RANDOM_STATE = 42    # fixed seed so results are reproducible

# ── Create all required directories on import ─────────────────────────────────
# This runs once when config is first imported, so every other module can
# safely write to these paths without checking first.
for _dir in (
    DATA_DIR,
    os.path.join(DATA_DIR, "raw"),
    os.path.join(DATA_DIR, "processed"),
    MODEL_DIR,
    OUTPUT_DIR,
):
    os.makedirs(_dir, exist_ok=True)
