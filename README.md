# Fake Job Posting Detection System

Detects fraudulent job postings using NLP and Multinomial Naive Bayes.

**Tech stack:** Python · pandas · scikit-learn · NLTK · TF-IDF · joblib · matplotlib · seaborn

---

## Project Structure

```
Fake_Job_Posting_Detection_System/
├── config.py                  ← all settings and file paths
├── main.py                    ← run this to execute the full pipeline
├── setup.py                   ← run this ONCE to install packages
├── requirements.txt           ← list of required packages
├── data/
│   └── raw/
│       └── job_dataset.csv    ← place your dataset here
├── models/                    ← saved model files (created automatically)
├── outputs/                   ← reports and confusion matrix (created automatically)
└── src/
    ├── data_preprocessing.py  ← load, clean, combine text columns
    ├── feature_extraction.py  ← TF-IDF vectorisation + train/test split
    ├── model_training.py      ← train Naive Bayes, tune alpha, save model
    ├── evaluation.py          ← accuracy, F1, confusion matrix
    └── prediction.py          ← predict new job descriptions
```

---

## How to Run

### Step 1 — Open the correct folder in VS Code

```
File → Open Folder → select Fake_Job_Posting_Detection_System
```

### Step 2 — Select Python interpreter in VS Code

Press `Ctrl + Shift + P` → type **Python: Select Interpreter** → choose Python 3.x

### Step 3 — Install packages (run once)

Open the VS Code terminal (`Ctrl + `` ` ``) and run:

```bash
python setup.py
```

Or manually:

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

### Step 4 — Place your dataset

Make sure your CSV file is at:
```
data/raw/job_dataset.csv
```

Required columns: `title`, `description`, `requirements`, `company_profile`, `benefits`, `fraudulent`

### Step 5 — Run the pipeline

```bash
python main.py
```

---

## Expected Output

```
============================================================
  FAKE JOB POSTING DETECTION SYSTEM
  NLP Pipeline  |  TF-IDF  +  Multinomial Naive Bayes
============================================================

╔══════════════════════════════════════════════════════════╗
║  STEP 1 / 6  ─  LOAD DATA                               ║
╚══════════════════════════════════════════════════════════╝
  Rows × Columns : 17,880 × 6
  Class balance  : 17,014 real  /  866 fake  (4.8% fake)

╔══════════════════════════════════════════════════════════╗
║  STEP 4 / 6  ─  TRAINING                                ║
╚══════════════════════════════════════════════════════════╝
  alpha = 0.1    →  F1 = 0.9387  ← best

╔══════════════════════════════════════════════════════════╗
║  STEP 6 / 6  ─  PREDICTION                              ║
╚══════════════════════════════════════════════════════════╝
  PREDICTION   : ✅  REAL JOB   (confidence 97.3%)
  PREDICTION   : 🚨  FAKE JOB   (confidence 94.8%)
```

---

## Fixing Orange Errors in VS Code

Orange underlines on imports mean VS Code cannot find the packages.

**Fix:**
1. Press `Ctrl + Shift + P`
2. Type **Python: Select Interpreter**
3. Choose the interpreter where you ran `pip install`
4. If still showing errors, run `python setup.py` again in the terminal

---

## Output Files

After running `main.py`:

| File | Description |
|---|---|
| `models/naive_bayes_model.pkl` | Trained model |
| `models/tfidf_vectorizer.pkl` | Fitted TF-IDF vectorizer |
| `outputs/classification_report.txt` | Accuracy, precision, recall, F1 |
| `outputs/confusion_matrix.png` | Confusion matrix heatmap |
| `data/processed/cleaned_data.csv` | Cleaned text data |
