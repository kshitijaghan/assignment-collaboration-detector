# Honest Summary: What This Project Does and Does Not Prove

## What Works Reliably
- Document extraction (TXT, PDF, DOCX) is tested and works.
- Lexical similarity (TF-IDF, Jaccard, containment, character 3-grams) is deterministic and reproducible.
- Shared phrase detection correctly finds contiguous matching passages of 4+ words.
- The Streamlit app runs locally and produces downloadable reports.
- The classifier uses all 7 features together — TF-IDF is not dominant.

## What Is Experimental
- The classifier (Logistic Regression over 7 features) was trained on 24 synthetic
  pairs and evaluated on 9 held-out pairs. Test accuracy was 55.56% (F1 = 50%).
- This is NOT sufficient evidence that the classifier generalises to real submissions.
- All features are lexical; the model cannot detect conceptual paraphrasing.

## Known Failure Modes
- **False positives:** common template text (assignment prompts, standard definitions)
  triggers reuse predictions even when students worked independently.
- **False negatives:** paraphrased reuse is missed because word overlap is low.
- **Small test set:** with 9 examples, one error changes accuracy by ~11%.

## What Would Make It Better (Not Done Here)
1. 200+ labelled pairs from real submissions with institutional consent.
2. Semantic features (sentence embeddings) added on top of lexical features.
3. Evaluation on a held-out set of at least 50 examples, with confidence intervals.
4. Per-category evaluation (exact / partial / paraphrase / independent).

## Why the Demo Pairs Look Good
The three demo pairs were written by hand to show one clear example of each case.
They demonstrate the interface, not the model's real-world accuracy.
