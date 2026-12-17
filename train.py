

import os
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".mplconfig"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocess import LABEL_NAMES, load_dataset


OUTPUT_DIR = "outputs"
MODEL_PATH = "safetext_model.joblib"
ALPHAS = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
CLASS_LABELS = ["Ham (0)", "Spam (1)", "Phishing (2)"]


def plot_class_distribution(df: pd.DataFrame, output_dir: str) -> None:
    """Save a bar chart showing Ham, Spam, and Phishing counts after cleaning."""
    counts = df["target"].value_counts().sort_index()
    labels = [f"{LABEL_NAMES[i]} ({i})" for i in counts.index]
    palette = ["#4C72B0", "#DD8452", "#C44E52"]

    plt.figure(figsize=(7, 4.5))
    sns.barplot(x=labels, y=counts.values, hue=labels, palette=palette, legend=False)
    for i, val in enumerate(counts.values):
        plt.text(i, val + 60, str(val), ha="center", fontweight="bold")
    plt.title("Dataset Class Distribution (After Merging & Deduplication)")
    plt.ylabel("Number of Messages")
    plt.ylim(0, max(counts.values) * 1.14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "class_distribution.png"), dpi=150)
    plt.close()


def plot_alpha_tuning(
    tfidf_cv_results: dict, count_cv_results: dict, output_dir: str
) -> None:
    """Plot 5-fold CV macro F1-score across alpha values for TF-IDF vs. CountVectorizer."""
    plt.figure(figsize=(7, 4.5))
    plt.plot(
        ALPHAS,
        tfidf_cv_results["mean_test_score"],
        marker="o",
        label="TF-IDF + MultinomialNB",
    )
    plt.plot(
        ALPHAS,
        count_cv_results["mean_test_score"],
        marker="s",
        label="CountVectorizer + MultinomialNB",
    )
    plt.xscale("log")
    plt.xlabel("Smoothing Parameter (alpha, log scale)")
    plt.ylabel("5-Fold CV Macro F1-Score")
    plt.title("MultinomialNB Alpha Tuning (5-Fold Cross-Validation)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "alpha_tuning.png"), dpi=150)
    plt.close()


def plot_model_comparison(results_df: pd.DataFrame, output_dir: str) -> None:
    """Plot CV Macro F1 and Test Macro Precision/Recall/F1 across all models."""
    melted = results_df.melt(
        id_vars="Model",
        value_vars=["CV Macro F1", "Test Precision (Macro)", "Test Recall (Macro)", "Test F1 (Macro)"],
        var_name="Metric",
        value_name="Score",
    )
    plt.figure(figsize=(9.5, 5))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="Set2")
    plt.ylim(0.5, 1.02)
    plt.title("3-Class Model & Vectorizer Comparison (Ham / Spam / Phishing)")
    plt.ylabel("Score")
    plt.xticks(rotation=10)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "model_comparison.png"), dpi=150)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, model_name: str, output_dir: str) -> None:
    """Plot a 3x3 Seaborn heatmap for the selected model's test confusion matrix."""
    plt.figure(figsize=(6.5, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[f"Pred {c}" for c in CLASS_LABELS],
        yticklabels=[f"Actual {c}" for c in CLASS_LABELS],
    )
    plt.title(f"3-Class Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close()


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load & Clean Data
    # ------------------------------------------------------------------
    df = load_dataset(spam_csv="spam.csv", phishing_csv="phishing.csv")
    print(f"Dataset loaded: {len(df)} unique messages")
    print(df["label"].value_counts().to_string())
    plot_class_distribution(df, OUTPUT_DIR)

    # Stratified 80/20 train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["target"],
        test_size=0.20,
        stratify=df["target"],
        random_state=42,
    )
    raw_test_messages = df.loc[X_test.index, "text"]
    print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")

    # 5-fold stratified cross-validation on training set only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # ------------------------------------------------------------------
    # 2. Define Pipelines & Tune via Cross-Validation
    # ------------------------------------------------------------------
    # Model A: TF-IDF + MultinomialNB (tuned over alpha)
    tfidf_nb_pipe = Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("clf", MultinomialNB()),
    ])
    tfidf_nb_grid = GridSearchCV(
        tfidf_nb_pipe,
        param_grid={"clf__alpha": ALPHAS},
        cv=cv,
        scoring="f1_macro",
        n_jobs=1,
    )
    tfidf_nb_grid.fit(X_train, y_train)

    # Model B: CountVectorizer + MultinomialNB (tuned over alpha)
    count_nb_pipe = Pipeline([
        ("vectorizer", CountVectorizer()),
        ("clf", MultinomialNB()),
    ])
    count_nb_grid = GridSearchCV(
        count_nb_pipe,
        param_grid={"clf__alpha": ALPHAS},
        cv=cv,
        scoring="f1_macro",
        n_jobs=1,
    )
    count_nb_grid.fit(X_train, y_train)

    # Plot alpha tuning curve
    plot_alpha_tuning(tfidf_nb_grid.cv_results_, count_nb_grid.cv_results_, OUTPUT_DIR)

    # Model C: TF-IDF + Logistic Regression (baseline)
    logreg_pipe = Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    logreg_cv_f1 = cross_val_score(
        logreg_pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=1
    ).mean()
    logreg_pipe.fit(X_train, y_train)

    # ------------------------------------------------------------------
    # 3. Compare Models (Select Best by CV Macro F1-Score Only)
    # ------------------------------------------------------------------
    candidates = [
        {
            "name": f"TF-IDF + MultinomialNB (alpha={tfidf_nb_grid.best_params_['clf__alpha']})",
            "cv_f1": tfidf_nb_grid.best_score_,
            "estimator": tfidf_nb_grid.best_estimator_,
        },
        {
            "name": f"CountVec + MultinomialNB (alpha={count_nb_grid.best_params_['clf__alpha']})",
            "cv_f1": count_nb_grid.best_score_,
            "estimator": count_nb_grid.best_estimator_,
        },
        {
            "name": "TF-IDF + LogisticRegression",
            "cv_f1": logreg_cv_f1,
            "estimator": logreg_pipe,
        },
    ]

    comparison_rows = []
    for item in candidates:
        est = item["estimator"]
        y_pred = est.predict(X_test)
        comparison_rows.append({
            "Model": item["name"],
            "CV Macro F1": round(item["cv_f1"], 4),
            "Test Precision (Macro)": round(precision_score(y_test, y_pred, average="macro"), 4),
            "Test Recall (Macro)": round(recall_score(y_test, y_pred, average="macro"), 4),
            "Test F1 (Macro)": round(f1_score(y_test, y_pred, average="macro"), 4),
        })

    results_df = pd.DataFrame(comparison_rows)
    print("\n--- Model Comparison (3-Class Macro Metrics) ---")
    print(results_df.to_string(index=False))
    plot_model_comparison(results_df, OUTPUT_DIR)

    # Choose best model strictly using CV Macro F1-score
    best_candidate = max(candidates, key=lambda c: c["cv_f1"])
    best_name = best_candidate["name"]
    best_model = best_candidate["estimator"]
    print(f"\nSelected Best Model (by 5-Fold CV Macro F1): {best_name}")

    # ------------------------------------------------------------------
    # 4. Detailed Evaluation of Selected Model on Test Set
    # ------------------------------------------------------------------
    y_pred_best = best_model.predict(X_test)
    y_probs_best = best_model.predict_proba(X_test)

    print("\n--- Classification Report (Test Set) ---")
    print(classification_report(y_test, y_pred_best, target_names=CLASS_LABELS, digits=4))

    cm = confusion_matrix(y_test, y_pred_best)
    print("--- 3x3 Confusion Matrix (Test Set) ---")
    print(cm)
    plot_confusion_matrix(cm, best_name, OUTPUT_DIR)

    # ------------------------------------------------------------------
    # 5. Misclassified Messages Analysis
    # ------------------------------------------------------------------
    misclassified = pd.DataFrame({
        "original_text": raw_test_messages.values,
        "clean_text": X_test.values,
        "actual": [LABEL_NAMES[y] for y in y_test.values],
        "predicted": [LABEL_NAMES[y] for y in y_pred_best],
        "p_ham": np.round(y_probs_best[:, 0], 4),
        "p_spam": np.round(y_probs_best[:, 1], 4),
        "p_phishing": np.round(y_probs_best[:, 2], 4),
    })
    misclassified = misclassified[misclassified["actual"] != misclassified["predicted"]].copy()
    misclassified.to_csv(os.path.join(OUTPUT_DIR, "misclassified.csv"), index=False)

    print(f"\nTotal Misclassified: {len(misclassified)}")
    print(misclassified.groupby(["actual", "predicted"]).size().to_string())

    fp_ham = misclassified[misclassified["actual"] == "Ham"]
    print(f"\nFalse Positives (Ham -> Spam/Phishing): {len(fp_ham)}")
    for _, row in fp_ham.iterrows():
        print(
            f"  [{row['actual']} -> {row['predicted']} | "
            f"p_spam={row['p_spam']:.3f}, p_phish={row['p_phishing']:.3f}] "
            f"{row['original_text']}"
        )

    # ------------------------------------------------------------------
    # 6. Save Best Pipeline for Streamlit App
    # ------------------------------------------------------------------
    joblib.dump(best_model, MODEL_PATH)
    print(f"\nSaved best pipeline to {MODEL_PATH}")


if __name__ == "__main__":
    main()
