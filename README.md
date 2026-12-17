# SafeText AI — SMS Spam & Phishing Detection

**Course:** CSE 421 (Artificial Intelligence)  
**Classes:** `Ham` (`0`), `Spam` (`1`), and `Phishing` (`2`)

---

## Project Structure

- `preprocess.py` — Shared data loader merging `phishing.csv` (SMS Phishing Dataset, `Dataset_5971.csv`) and `spam.csv` (Kaggle SMS Spam Collection, `latin-1`), deduplicating on message text, mapping `ham=0, spam=1, phishing/smishing=2`, and applying the shared `clean_text()` function (lowercase, punctuation removal, NLTK tokenization, stopword removal).
- `train.py` — Stratified 80/20 split (`random_state=42`), scikit-learn `Pipeline`s (fitting vectorizers only on training folds), 5-fold CV hyperparameter tuning (`alpha`) using macro F1-score for `MultinomialNB` with TF-IDF vs. `CountVectorizer`, `LogisticRegression` baseline, 3-class test evaluation, Matplotlib/Seaborn plots, and misclassified message export.
- `app.py` — Streamlit web application using the same `clean_text()` function and saved `safetext_model.joblib` pipeline to output the predicted class (`Ham`, `Spam`, or `Phishing`) and class probabilities.
- `requirements.txt` — Python package dependencies.
- `outputs/` — Generated evaluation charts (`class_distribution.png`, `alpha_tuning.png`, `model_comparison.png`, `confusion_matrix.png`) and `misclassified.csv`.

---

## Setup & Run Commands

### 1. Create and activate a virtual environment (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies
```powershell
pip install -r requirements.txt
```

### 3. Train and evaluate the 3-class models
```powershell
python train.py
```
This merges `phishing.csv` and `spam.csv`, trains and cross-validates all candidate pipelines, selects the best model by 5-fold CV macro F1-score, prints 3-class metrics and misclassified messages, saves charts to `outputs/`, and exports `safetext_model.joblib`.

### 4. Launch the Streamlit app
```powershell
streamlit run app.py
```
