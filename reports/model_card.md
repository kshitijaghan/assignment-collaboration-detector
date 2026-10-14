# Model Card: Pairwise Collaboration Classifier Baseline

## 1. Model Overview
- **Model Name:** Logistic Regression Collaboration Baseline
- **Version:** 1.0.0
- **Framework:** scikit-learn (`Pipeline` with `StandardScaler` + `LogisticRegression`)
- **Model Type:** Supervised binary classification on 7 explainable pairwise similarity features.
- **Trained on:** Curated synthetic pairwise academic dataset.

## 2. Intended Use & Scope
- **Primary Use:** To triage assignment pairs and highlight potential collaboration patterns for **human pedagogical review**.
- **Out-of-Scope Use:**
  - Automated disciplinary decisions or academic misconduct accusations.
  - Final determination of plagiarism without manual inspection.
  - Deployment on live student cohorts without prior validation on institutional datasets.

## 3. Input Features
The classifier does not ingest raw unstructured text directly. Instead, it operates on a fixed 7-dimensional relational feature vector:

1. `tfidf_cosine`: Cosine similarity of unigram & bigram TF-IDF representations.
2. `token_jaccard`: Jaccard similarity index on unique word tokens ($|A \cap B| / |A \cup B|$).
3. `token_overlap_coef`: Szymkiewicz–Simpson containment score ($|A \cap B| / \min(|A|, |B|)$).
4. `length_ratio`: Relative word count ratio ($\min(L_a, L_b) / \max(L_a, L_b)$).
5. `shared_4gram_count_log`: Natural log ($\log(1 + N)$) of shared continuous phrases with $\ge 4$ words.
6. `max_shared_phrase_len_log`: Natural log of the longest continuous shared phrase.
7. `char_3gram_similarity`: Jaccard similarity on character 3-grams to capture morphological overlap.

## 4. Training Procedure & Leakage Prevention
- **Leakage Prevention:** Uses `GroupShuffleSplit` partitioned on `source_prompt_id`. This guarantees that assignment prompts present in the training partition never appear in the test partition.
- **Regularization:** $L_2$ regularization with penalty coefficient $C=1.0$.
- **Standardization:** All feature columns are zero-mean and unit-variance scaled via `StandardScaler`.

## 5. Performance Summary
Empirical metrics on the held-out test split (partitioned by unseen prompt topics):
- **Test Accuracy:** 55.56%
- **Test Precision:** 50.00%
- **Test Recall:** 50.00%
- **Test F1-Score:** 50.00%
- **Confusion Matrix:** 3 True Negatives, 2 False Positives, 2 False Negatives, 2 True Positives.

## 6. Ethical Considerations & Limitations
- **Explainability Over Black-Box Confidence:** By using linear logistic regression over interpretable features, educators can review the exact feature values (e.g. 12-word exact phrase match) that influenced the score.
- **Probabilities are Not Guilt:** The model's output probability reflects similarity feature alignment, not the probability that a student cheated.
- **Audit Findings:** See `reports/feature_audit.md` for a full breakdown of feature coefficients, dominance analysis, and discussion of why the 55.56% baseline accuracy mandates human-in-the-loop review.

