# SafeText AI — Final Project Report & Viva Q&A (3-Class: Ham, Spam, Phishing)

**Course:** CSE 421 (Artificial Intelligence)  
**Project:** SafeText AI (SMS Spam & Phishing Detection)

---

## 1. Dataset & Preprocessing (`preprocess.py`)

- **Sources:**
  - **SMS Phishing Dataset (`phishing.csv`, `Dataset_5971.csv`):** 5,971 messages labeled `ham`, `spam`, or `Smishing`/`smishing`.
  - **SMS Spam Collection (`spam.csv`, `latin-1` encoding):** 5,574 raw rows labeled `ham` or `spam`.
- **Merging & Deduplication:** `phishing.csv` and `spam.csv` were merged (`phishing.csv` prioritized so specific `phishing`/`smishing` annotations take precedence over generic `spam` labels), missing rows were dropped, and duplicate message texts were removed, leaving **6,155 unique messages**:
  - **Ham (`0`):** 5,089 messages (82.68%)
  - **Phishing (`2`):** 543 messages (8.82%)
  - **Spam (`1`):** 523 messages (8.50%)
- **Shared Text-Cleaning Function (`clean_text`):** Used identically in `train.py` and `app.py`:
  1. Lowercase conversion
  2. Punctuation removal (`string.punctuation`)
  3. Tokenization via NLTK `word_tokenize`
  4. English stopword removal via NLTK `stopwords`
- **Train/Test Split:** Stratified **80/20** split (`random_state=42`):
  - **Training set:** 4,924 messages
  - **Test set:** 1,231 messages (1,018 Ham, 104 Spam, 109 Phishing)

---

## 2. Modeling & Cross-Validation (`train.py`)

To prevent data leakage, all vectorizers (`TfidfVectorizer` and `CountVectorizer`) were wrapped inside `scikit-learn` `Pipeline` objects so vocabulary fitting occurred **only on training folds** during 5-fold `StratifiedKFold` cross-validation (`random_state=42`).

Hyperparameter tuning (`clf__alpha` in `[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]`) was performed with `GridSearchCV` optimizing 5-fold CV **Macro F1-score** (treating Ham, Spam, and Phishing equally), and the final model was selected strictly by CV Macro F1-score:

| Model | Best `alpha` | 5-Fold CV Macro F1 | Test Macro Precision | Test Macro Recall | Test Macro F1 |
|---|---:|---:|---:|---:|---:|
| **CountVectorizer + MultinomialNB (Selected)** | **0.25** | **0.8647** | 0.8698 | 0.8521 | 0.8607 |
| TF-IDF + MultinomialNB | 0.10 | 0.8583 | 0.8763 | 0.8287 | 0.8506 |
| TF-IDF + LogisticRegression (Baseline) | — | 0.7839 | 0.9134 | 0.7758 | 0.8312 |

---

## 3. Test Set Evaluation (`CountVectorizer + MultinomialNB`, `alpha=0.25`)

- **Overall Accuracy:** `0.9545` (95.45%)
- **Macro Average:** Precision = `0.8698`, Recall = `0.8521`, F1-score = `0.8607`
- **Per-Class Metrics:**
  - **Ham (`0`):** Precision = `0.9825`, Recall = `0.9902`, F1 = `0.9863` (support = 1,018)
  - **Spam (`1`):** Precision = `0.7778`, Recall = `0.7404`, F1 = `0.7586` (support = 104)
  - **Phishing (`2`):** Precision = `0.8491`, Recall = `0.8257`, F1 = `0.8372` (support = 109)
- **3x3 Confusion Matrix:**

|  | Pred Ham (`0`) | Pred Spam (`1`) | Pred Phishing (`2`) |
|---|---:|---:|---:|
| **Actual Ham (`0`)** | **1,008** | 6 | 4 |
| **Actual Spam (`1`)** | 15 | **77** | 12 |
| **Actual Phishing (`2`)** | 3 | 16 | **90** |

Generated charts in `outputs/`:
- `outputs/class_distribution.png`
- `outputs/alpha_tuning.png`
- `outputs/model_comparison.png`
- `outputs/confusion_matrix.png`

---

## 4. Misclassified Messages Analysis (`outputs/misclassified.csv`)

Total misclassified on the 1,231-message test set: **56**
- `Phishing -> Spam`: 16 | `Spam -> Phishing`: 12 (28 confusions between the two malicious classes due to shared urgency/link/call-to-action words)
- `Spam -> Ham`: 15 | `Phishing -> Ham`: 3
- `Ham -> Spam`: 6 | `Ham -> Phishing`: 4 (**10 False Positives**)

### False Positives (Ham -> Spam/Phishing — 10 cases)
1. `"what is your account number?"` (`Ham -> Phishing`, `p_phish=0.633`) — Contains `"account"` and `"number"`, which are heavily associated with bank/credential phishing.
2. `"After completed degree. There is no use in joining finance."` (`Ham -> Phishing`, `p_phish=0.937`) — Financial term `"finance"` triggered phishing probability.
3. `"We have sent JD for Customer Service cum Accounts Executive to ur mail id, For details contact us"` (`Ham -> Phishing`, `p_phish=0.762`) — Contains `"customer"`, `"service"`, `"accounts"`, `"contact"`, `"mail"`, which resemble customer-support phishing.
4. `"We have all rounder:)so not required:)"` (`Ham -> Phishing`, `p_phish=0.794`) — Short informal text where `"required"` skewed toward phishing.
5. `"Dhoni have luck to win some big title.so we will win:)"` (`Ham -> Spam`, `p_spam=0.925`) — Words `"win"` and `"luck"` strongly correlate with prize/lottery spam.
6. `"70 mins but i had to stop somewhere first."` (`Ham -> Spam`, `p_spam=0.886`) — `"mins"` and `"stop"` appear frequently in SMS spam (`STOP` opt-outs, free minutes).
7. `"How was txting and driving"` (`Ham -> Spam`, `p_spam=0.861`), `"U repeat e instructions again. Wat's e road name of ur house?"` (`Ham -> Spam`, `p_spam=0.772`), `"Which channel:-):-):):-)."` (`Ham -> Spam`, `p_spam=0.579`), `"Yes we are chatting too."` (`Ham -> Spam`, `p_spam=0.481`) — SMS abbreviations (`"txting"`, `"u"`, `"ur"`) and chat/channel terms overlap with casual spam.

---

## 5. Short Viva Questions & Answers

1. **Q: How did you add phishing detection when `spam.csv` only had `ham` and `spam`?**  
   **A:** We merged `spam.csv` with the public SMS Phishing Dataset (`Dataset_5971.csv` / `phishing.csv`), normalized `Smishing` to `Phishing`, deduplicated on message text (giving `phishing.csv` priority), and trained a 3-class classifier (`Ham=0`, `Spam=1`, `Phishing=2`).

2. **Q: Why did you switch cross-validation scoring from binary `f1` to `f1_macro`?**  
   **A:** In 3-class imbalanced data (82.7% Ham, 8.5% Spam, 8.8% Phishing), `f1_macro` computes F1 for each class independently and averages them equally, ensuring `Spam` and `Phishing` performance is weighted just as much as `Ham`.

3. **Q: Why do `Spam` and `Phishing` sometimes get confused with each other (28 of 56 errors)?**  
   **A:** Both classes use urgency, rewards, links, and call-to-action words (`"win"`, `"claim"`, `"click"`, `"urgent"`, `"account"`), so bag-of-words models occasionally swap `Spam` and `Phishing` even while correctly flagging them as non-`Ham`.

4. **Q: Why did you wrap the vectorizer inside a scikit-learn `Pipeline`?**  
   **A:** To prevent data leakage so `CountVectorizer` or `TfidfVectorizer` fits its vocabulary only on training folds inside cross-validation and never sees validation/test messages during `.fit()`.

5. **Q: Why is `CountVectorizer + MultinomialNB (alpha=0.25)` chosen over `TF-IDF + LogisticRegression`?**  
   **A:** It achieved the highest 5-fold CV Macro F1 (`0.8647` vs. `0.8583` for TF-IDF+NB and `0.7839` for LogisticRegression). Model selection is done strictly on CV, not on the test set.
