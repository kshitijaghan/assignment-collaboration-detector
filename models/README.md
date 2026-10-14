# Models Directory

This directory stores trained model pipelines, feature scalers, and evaluation metadata artifacts.

## Files

- `classifier.joblib`: Serialized scikit-learn `Pipeline` consisting of:
  - `StandardScaler`: Normalizes the 7 explainable pairwise feature dimensions.
  - `LogisticRegression`: Linear decision boundary with $L_2$ regularization ($C=1.0$).
- `evaluation_metrics.json`: Empirical performance metrics (Accuracy, Precision, Recall, F1, Confusion Matrix, and feature coefficients) computed strictly on the held-out test split.

## Safety & Graceful Degradation

If `classifier.joblib` or `evaluation_metrics.json` is missing or corrupted:
- `ComparisonEngine` continues executing lexical similarity (TF-IDF, Token Overlap, Shared Phrases) with 100% functionality.
- The user interface indicates that the statistical classifier is disabled rather than fabricating predictions.
