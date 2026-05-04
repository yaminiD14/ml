"""
main.py
-------
Entry point for the Fake Job Posting Detection System.
Runs the complete pipeline from raw data to final predictions.

Pipeline
--------
  Step 1 – Load Data        : read CSV, validate columns, show class balance
  Step 2 – Preprocessing    : clean text, combine columns, remove stopwords
  Step 3 – Feature Extraction: stratified split + TF-IDF vectorisation
  Step 4 – Training         : auto-tune alpha, train Naive Bayes, save model
  Step 5 – Evaluation       : accuracy, F1, confusion matrix on test set
  Step 6 – Prediction       : run model on sample job descriptions

Run:
    python main.py
"""

import sys
import os
import time

# Add project root to sys.path so all src.* imports resolve correctly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.data_preprocessing import load_data, combine_text_columns, clean_text
from src.feature_extraction  import extract_features
from src.model_training       import tune_alpha, train_model, save_model
from src.evaluation           import evaluate_model
from src.prediction           import predict

# ─────────────────────────────────────────────────────────────────────────────
# Sample job descriptions
# Edit or add entries here to test any job description you like.
# Fields mirror your dataset columns (title, description, requirements, etc.)
# ─────────────────────────────────────────────────────────────────────────────
SAMPLE_JOBS = [
    {
        "label":       "REAL JOB  (expected: ✅ REAL)",
        "title":       "Software Engineer – Backend",
        "description": (
            "We are looking for a Backend Software Engineer to join our "
            "growing engineering team. You will design and build scalable "
            "REST APIs, collaborate with frontend developers, and participate "
            "in code reviews. We offer a competitive salary, health insurance, "
            "and flexible working hours."
        ),
        "requirements": (
            "3+ years of experience with Python or Java. "
            "Strong understanding of databases (PostgreSQL, Redis). "
            "Experience with Docker and CI/CD pipelines. "
            "Good communication skills and ability to work in a team."
        ),
        "benefits": "Health insurance, annual bonus, remote work options.",
    },
    {
        "label":       "FAKE JOB  (expected: 🚨 FAKE)",
        "title":       "Work From Home – Earn $5000 Weekly!",
        "description": (
            "URGENT HIRING!! Make $5000 every week working from home! "
            "No experience needed. No degree required. Just follow our "
            "simple system and start earning TODAY. Positions are filling "
            "fast — act NOW before it's too late!!!"
        ),
        "requirements": (
            "Must be 18 or older. Must have a bank account to receive payments. "
            "Send your personal details and a small $49 registration fee "
            "to get your starter kit. 100% guaranteed income!!!"
        ),
        "benefits": "Unlimited earning potential. Work anywhere. Be your own boss!",
    },
    {
        "label":       "REAL JOB  (expected: ✅ REAL)",
        "title":       "Data Analyst – Marketing",
        "description": (
            "Join our analytics team to drive data-informed marketing decisions. "
            "You will build dashboards, analyse campaign performance, and present "
            "insights to stakeholders. We offer mentorship, a learning budget, "
            "and a collaborative work environment."
        ),
        "requirements": (
            "Proficiency in SQL and Excel. Experience with Tableau or Power BI. "
            "Familiarity with Google Analytics. Strong attention to detail "
            "and ability to communicate findings clearly."
        ),
        "benefits": "Learning budget, flexible hours, team events.",
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# Display helpers
# ─────────────────────────────────────────────────────────────────────────────

TOTAL_STEPS = 6
W = 60   # banner width


def _banner(step: int, title: str, subtitle: str) -> float:
    """
    Print a boxed step header.  Returns the current time so the caller
    can measure how long the step takes.

    Output example:
    ╔══════════════════════════════════════════════════════════╗
    ║  STEP 1 / 6  ─  LOAD DATA                               ║
    ║  Read CSV, validate columns, show class balance          ║
    ╚══════════════════════════════════════════════════════════╝
    """
    inner  = W - 2                          # width inside the box borders
    top    = "╔" + "═" * inner + "╗"
    bot    = "╚" + "═" * inner + "╝"
    line1  = f"  STEP {step} / {TOTAL_STEPS}  ─  {title.upper()}"
    line2  = f"  {subtitle}"

    print(f"\n{top}")
    print(f"║{line1:<{inner}}║")
    print(f"║{line2:<{inner}}║")
    print(f"{bot}")

    return time.time()


def _done(t0: float) -> None:
    """Print a 'step complete' line with elapsed time."""
    print(f"  {'─'*38}")
    print(f"  ✔  Done  ({time.time() - t0:.1f}s)")


def _build_text(job: dict) -> str:
    """
    Combine a sample job dict into one string, mirroring how the
    preprocessing pipeline combines dataset columns.
    """
    fields = ["title", "description", "requirements", "company_profile", "benefits"]
    return " ".join(job.get(f, "").strip() for f in fields if job.get(f, "").strip())


def _print_prediction_card(index: int, job: dict, result: dict) -> None:
    """
    Print a formatted prediction card showing the input and verdict.

    Layout:
      ─────────────────────────────────────────────────────────
      Sample #1  |  REAL JOB (expected: ✅ REAL)
      ─────────────────────────────────────────────────────────
      Title        : Software Engineer – Backend
      Description  : We are looking for a Backend…
      Requirements : 3+ years of experience…
      ─────────────────────────────────────────────────────────
      PREDICTION   : ✅  REAL JOB
      Confidence   : [████████████████████] 97.3%
      Probability  : Real = 97.3%   |   Fake = 2.7%
      ─────────────────────────────────────────────────────────
    """
    real_pct   = result["probability"]["Real"]
    fake_pct   = result["probability"]["Fake"]
    confidence = max(real_pct, fake_pct)

    # 20-character ASCII confidence bar
    filled = int(confidence * 20)
    bar    = "█" * filled + "░" * (20 - filled)

    verdict = "🚨  FAKE JOB" if result["label"] == 1 else "✅  REAL JOB"
    sep     = "  " + "─" * (W - 2)

    print(sep)
    print(f"  Sample #{index}  |  {job['label']}")
    print(sep)
    print(f"  Title        : {job.get('title', 'N/A')}")
    print(f"  Description  : {job.get('description', '')[:70]}…")
    print(f"  Requirements : {job.get('requirements', '')[:70]}…")
    print(sep)
    print(f"  PREDICTION   : {verdict}")
    print(f"  Confidence   : [{bar}] {confidence:.1%}")
    print(f"  Probability  : Real = {real_pct:.1%}   |   Fake = {fake_pct:.1%}")
    print(sep)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline steps  (each is a self-contained function)
# ─────────────────────────────────────────────────────────────────────────────

def step1_load_data():
    """Read the raw CSV and show a quick dataset summary."""
    t = _banner(1, "Load Data",
                "Read CSV, validate columns, show class balance")
    print(f"  File           : {config.RAW_DATA_PATH}")
    print(f"  Expect columns : {config.TEXT_COLUMNS + [config.LABEL_COLUMN]}")

    df = load_data(config.RAW_DATA_PATH)
    _done(t)
    return df


def step2_preprocess(df):
    """Combine text columns, clean text, remove stopwords."""
    t = _banner(2, "Preprocessing",
                "Combine columns → lowercase → remove stopwords → tokenize")

    # combine_text_columns adds the 'text' column to df
    df = combine_text_columns(df)

    print("  Cleaning text  : lowercasing, removing stopwords…")
    df["text"] = df["text"].apply(clean_text)

    # Drop rows where cleaning produced an empty string
    before = len(df)
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)
    if len(df) < before:
        print(f"  Dropped        : {before - len(df)} empty rows after cleaning")
    print(f"  Final rows     : {len(df):,}")

    # Save cleaned data for inspection / reuse
    cols = ["text"] + ([config.LABEL_COLUMN] if config.LABEL_COLUMN in df.columns else [])
    os.makedirs(os.path.dirname(os.path.abspath(config.CLEANED_DATA_PATH)), exist_ok=True)
    df[cols].to_csv(config.CLEANED_DATA_PATH, index=False)
    print(f"  Saved to       : {config.CLEANED_DATA_PATH}")

    _done(t)
    return df


def step3_feature_extraction(df):
    """Stratified train/test split + TF-IDF vectorisation."""
    t = _banner(3, "Feature Extraction",
                "Stratified 80/20 split  →  TF-IDF vectorisation")

    X_train, X_test, y_train, y_test, vectorizer = extract_features(
        df                   = df,
        text_col             = config.TEXT_COLUMN,
        label_col            = config.LABEL_COLUMN,
        max_features         = config.MAX_FEATURES,
        min_df               = config.MIN_DF,
        max_df               = config.MAX_DF,
        ngram_range          = config.NGRAM_RANGE,
        test_size            = config.TEST_SIZE,
        random_state         = config.RANDOM_STATE,
        vectorizer_save_path = config.VECTORIZER_PATH,
    )
    _done(t)
    return X_train, X_test, y_train, y_test, vectorizer


def step4_training(X_train, y_train):
    """Auto-tune alpha via cross-validation, then train Naive Bayes."""
    t = _banner(4, "Training",
                "5-fold CV alpha tuning  →  train Naive Bayes  →  save model")
    print(f"  Algorithm      : Multinomial Naive Bayes")
    print(f"  Alpha search   : {config.NB_ALPHA_CANDIDATES}")

    best_alpha = tune_alpha(X_train, y_train)
    model      = train_model(X_train, y_train, alpha=best_alpha)
    save_model(model, config.MODEL_PATH)

    _done(t)
    return model


def step5_evaluation(model, X_test, y_test):
    """Evaluate on the held-out test set and save reports."""
    t = _banner(5, "Evaluation",
                "Accuracy · Precision · Recall · F1  +  Confusion Matrix")
    print(f"  Test samples   : {len(y_test):,}")

    evaluate_model(
        model            = model,
        X_test           = X_test,
        y_test           = y_test,
        report_save_path = config.REPORT_PATH,
        cm_save_path     = config.CONFUSION_MATRIX_PATH,
    )
    _done(t)


def step6_prediction(model, vectorizer):
    """Run the trained model on sample job descriptions."""
    t = _banner(6, "Prediction",
                "Classify sample job descriptions as REAL or FAKE")
    print(f"  Samples        : {len(SAMPLE_JOBS)}")
    print(f"  (Edit SAMPLE_JOBS at the top of main.py to test your own)\n")

    for i, job in enumerate(SAMPLE_JOBS, start=1):
        result = predict(_build_text(job), model, vectorizer)
        _print_prediction_card(i, job, result)

    _done(t)


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline():
    t_total = time.time()

    # ── Header ────────────────────────────────────────────────────────────────
    print("\n" + "═" * W)
    print("  FAKE JOB POSTING DETECTION SYSTEM")
    print("  NLP Pipeline  |  TF-IDF  +  Multinomial Naive Bayes")
    print("═" * W)

    # ── Run each step ─────────────────────────────────────────────────────────
    df                                     = step1_load_data()
    df                                     = step2_preprocess(df)
    X_train, X_test, y_train, y_test, vec  = step3_feature_extraction(df)
    model                                  = step4_training(X_train, y_train)
    step5_evaluation(model, X_test, y_test)
    step6_prediction(model, vec)

    # ── Footer ────────────────────────────────────────────────────────────────
    total = time.time() - t_total
    print(f"\n{'═' * W}")
    print(f"  PIPELINE COMPLETE  —  total time: {total:.1f}s")
    print(f"  Model    →  {config.MODEL_PATH}")
    print(f"  Report   →  {config.REPORT_PATH}")
    print(f"  Matrix   →  {config.CONFUSION_MATRIX_PATH}")
    print(f"{'═' * W}\n")


if __name__ == "__main__":
    run_pipeline()
