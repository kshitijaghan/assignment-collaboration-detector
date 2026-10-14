"""
evaluate_model.py

Evaluates the saved collaboration classifier on the held-out test set,
performs detailed error analysis, and writes reports to disk:
- reports/evaluation_report.md
- reports/error_analysis.md
"""

import json
import os
from typing import Dict, List
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
import joblib

from src.train_model import FEATURE_NAMES, build_feature_matrix


def run_detailed_evaluation(data_path: str, model_path: str, metrics_path: str, reports_dir: str):
    """
    Evaluates the model on test split, logs individual misclassifications,
    and produces evaluation_report.md and error_analysis.md.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    model = joblib.load(model_path)
    df = pd.read_csv(data_path)

    X = build_feature_matrix(df)
    y = df["label"].values.astype(int)
    groups = df["source_prompt_id"].values if "source_prompt_id" in df.columns else np.arange(len(df))

    # Same split logic as train_model
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    test_df = df.iloc[test_idx].copy().reset_index(drop=True)
    X_test = X[test_idx]
    y_test = y[test_idx]

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    test_df["predicted_label"] = y_pred
    test_df["predicted_probability"] = y_prob
    test_df["is_correct"] = test_df["predicted_label"] == test_df["label"]

    with open(metrics_path, "r") as f:
        metrics = json.load(f)

    os.makedirs(reports_dir, exist_ok=True)

    # 1. Generate Evaluation Report
    eval_report_path = os.path.join(reports_dir, "evaluation_report.md")
    eval_md = f"""# Model Evaluation Report: Assignment Collaboration Detector

## 1. Executive Summary
This report summarizes the empirical performance of the explainable baseline classifier trained to identify academic assignment reuse relationships. 

> [!IMPORTANT]
> **Data Origin Notice:** The baseline was trained and evaluated strictly on a curated synthetic dataset designed for pipeline validation. Metrics must not be misconstrued as empirical proof of accuracy on real student submissions.

## 2. Experimental Setup
- **Model Architecture:** Standardized Logistic Regression Pipeline (`StandardScaler` + `LogisticRegression(C=1.0)`)
- **Features Used:** 7 Pairwise Relational Features:
  - `tfidf_cosine`: TF-IDF unigram & bigram cosine similarity
  - `token_jaccard`: Jaccard token overlap
  - `token_overlap_coef`: Szymkiewicz–Simpson containment overlap
  - `length_ratio`: Relative word count ratio $\\min(L_a, L_b)/\\max(L_a, L_b)$
  - `shared_4gram_count_log`: Count of shared continuous phrases of length $\\ge 4$
  - `max_shared_phrase_len_log`: Longest shared continuous phrase length
  - `char_3gram_similarity`: Character 3-gram morphological overlap
- **Split Strategy:** `GroupShuffleSplit` partitioned by `source_prompt_id` to strictly prevent assignment prompt and template leakage between train and test partitions.

## 3. Quantitative Evaluation Metrics
The held-out test split evaluated **{metrics['test_samples']} pairs** across unseen prompt topics:

| Metric | Score | Interpretation |
| :--- | :--- | :--- |
| **Accuracy** | **{metrics['accuracy'] * 100:.2f}%** | Overall correct classifications on unseen topics |
| **Precision** | **{metrics['precision'] * 100:.2f}%** | Proportion of flagged pairs that were genuine reuses |
| **Recall** | **{metrics['recall'] * 100:.2f}%** | Proportion of actual reuses successfully flagged |
| **F1-Score** | **{metrics['f1_score'] * 100:.2f}%** | Harmonic balance between precision and recall |

### Confusion Matrix
```
                    Predicted Independent (0)   Predicted Reuse (1)
Actual Independent (0):         {metrics['confusion_matrix'][0][0]}                          {metrics['confusion_matrix'][0][1]}
Actual Reuse (1):               {metrics['confusion_matrix'][1][0]}                          {metrics['confusion_matrix'][1][1]}
```

## 4. Feature Weights & Explainability
Logistic regression feature coefficients indicate the directional contribution of each signal:

| Feature | Coefficient | Impact |
| :--- | :--- | :--- |
"""
    for feat, coef in metrics["feature_coefficients"].items():
        direction = "Positive (indicates reuse)" if coef > 0 else "Negative (indicates independence)"
        eval_md += f"| `{feat}` | {coef:+.4f} | {direction} |\n"

    eval_md += f"""
## 5. Methodological Takeaways
1. **Explainable features provide auditability:** Every prediction can be directly traced back to human-interpretable metrics like exact matching 4-grams and token overlap.
2. **Leakage prevention is vital:** Evaluating on unseen prompts tests true cross-topic generalization rather than prompt memorization.
3. **Similarity is never proof of wrongdoing:** As shown in the confusion matrix, automated classifiers produce both false positives and false negatives. Human pedagogical review is non-negotiable.
"""

    with open(eval_report_path, "w", encoding="utf-8") as f:
        f.write(eval_md)

    # 2. Generate Error Analysis
    error_analysis_path = os.path.join(reports_dir, "error_analysis.md")
    error_md = f"""# Qualitative Error Analysis

This document analyzes the misclassifications made by the baseline model on the held-out test set to inform pedagogical review procedures.

## 1. Summary of Misclassifications
Total Test Pairs: {len(test_df)}
- Correct Predictions: {int(test_df['is_correct'].sum())}
- Misclassifications: {int((~test_df['is_correct']).sum())}

## 2. Case-by-Case Breakdown of Test Pairs

"""
    for idx, row in test_df.iterrows():
        status = "CORRECT" if row["is_correct"] else "MISCLASSIFIED"
        label_str = "Known Reuse (1)" if row["label"] == 1 else "Independent (0)"
        pred_str = "Predicted Reuse (1)" if row["predicted_label"] == 1 else "Predicted Independent (0)"
        error_type = ""
        if not row["is_correct"]:
            if row["label"] == 0 and row["predicted_label"] == 1:
                error_type = "**[FALSE POSITIVE]** Independent submission mistakenly flagged as reuse."
            else:
                error_type = "**[FALSE NEGATIVE]** Reused submission missed by lexical baseline."

        error_md += f"""### Pair {row['pair_id']} — Category: `{row['category']}`
- **True Label:** {label_str}
- **Model Output:** {pred_str} (Probability: {row['predicted_probability']:.2%})
- **Status:** `{status}` {error_type}
- **Topic Prompt:** `{row['source_prompt_id']}`
- **Text A Preview:** *"{row['text_a'][:140]}..."*
- **Text B Preview:** *"{row['text_b'][:140]}..."*

---
"""

    error_md += """## 3. Systematic Failure Modes and Mitigation Strategies

### A. False Positives (Independent Work Flagged as Reuse)
1. **Causes:**
   - Standard academic definitions: Two students independently quoting textbook definitions (e.g. Big-O notation, OOP definitions).
   - Assignment boilerplate: Submission forms that include the instructor's questions verbatim before the student's answer.
2. **Mitigation:**
   - Instructors must review matching snippets to distinguish boilerplate prompt text from authentic student response text.
   - Ignore common boilerplate phrases of standard length.

### B. False Negatives (Collusion Missed by Lexical Baseline)
1. **Causes:**
   - Paraphrasing and synonym swapping: Students rewriting copied text using synonyms or altered sentence structures.
   - Structural reorganization: Moving paragraphs or using bullet points instead of prose.
2. **Mitigation:**
   - Lexical features alone cannot reliably detect deep semantic restructuring.
   - Reviewers should inspect conceptual similarity and structural outline rather than relying strictly on exact word matching.
"""

    with open(error_analysis_path, "w", encoding="utf-8") as f:
        f.write(error_md)

    print(f"Generated evaluation report: {eval_report_path}")
    print(f"Generated error analysis: {error_analysis_path}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_csv = os.path.join(base_dir, "data", "curated", "dataset.csv")
    mod_path = os.path.join(base_dir, "models", "classifier.joblib")
    met_path = os.path.join(base_dir, "models", "evaluation_metrics.json")
    rep_dir = os.path.join(base_dir, "reports")
    run_detailed_evaluation(data_csv, mod_path, met_path, rep_dir)
