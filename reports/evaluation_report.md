# Model Evaluation Report: Assignment Collaboration Detector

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
  - `length_ratio`: Relative word count ratio $\min(L_a, L_b)/\max(L_a, L_b)$
  - `shared_4gram_count_log`: Count of shared continuous phrases of length $\ge 4$
  - `max_shared_phrase_len_log`: Longest shared continuous phrase length
  - `char_3gram_similarity`: Character 3-gram morphological overlap
- **Split Strategy:** `GroupShuffleSplit` partitioned by `source_prompt_id` to strictly prevent assignment prompt and template leakage between train and test partitions.

## 3. Quantitative Evaluation Metrics
The held-out test split evaluated **9 pairs** across unseen prompt topics:

| Metric | Score | Interpretation |
| :--- | :--- | :--- |
| **Accuracy** | **55.56%** | Overall correct classifications on unseen topics |
| **Precision** | **50.00%** | Proportion of flagged pairs that were genuine reuses |
| **Recall** | **50.00%** | Proportion of actual reuses successfully flagged |
| **F1-Score** | **50.00%** | Harmonic balance between precision and recall |

### Confusion Matrix
```
                    Predicted Independent (0)   Predicted Reuse (1)
Actual Independent (0):         3                          2
Actual Reuse (1):               2                          2
```

## 4. Feature Weights & Explainability
Logistic regression feature coefficients indicate the directional contribution of each signal:

| Feature | Coefficient | Impact |
| :--- | :--- | :--- |
| `tfidf_cosine` | +0.4053 | Positive (indicates reuse) |
| `token_jaccard` | +0.5909 | Positive (indicates reuse) |
| `token_overlap_coef` | +0.6930 | Positive (indicates reuse) |
| `length_ratio` | -0.5404 | Negative (indicates independence) |
| `shared_4gram_count_log` | +0.5417 | Positive (indicates reuse) |
| `max_shared_phrase_len_log` | -0.0170 | Negative (indicates independence) |
| `char_3gram_similarity` | +0.6494 | Positive (indicates reuse) |

## 5. Methodological Takeaways
1. **Explainable features provide auditability:** Every prediction can be directly traced back to human-interpretable metrics like exact matching 4-grams and token overlap.
2. **Leakage prevention is vital:** Evaluating on unseen prompts tests true cross-topic generalization rather than prompt memorization.
3. **Similarity is never proof of wrongdoing:** As shown in the confusion matrix, automated classifiers produce both false positives and false negatives. Human pedagogical review is non-negotiable.
