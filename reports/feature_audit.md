# Model Feature & Performance Audit

**Audit Date:** 2026-10-14  
**Evaluated Artifacts:** `models/classifier.joblib`, `models/evaluation_metrics.json`  
**Dataset Partitions:** 15 training pairs, 9 held-out test pairs (partitioned by assignment prompt to prevent leakage)

---

## 1. Trained Feature Coefficients

The baseline model is a standard `scikit-learn` pipeline (`StandardScaler` + `LogisticRegression(C=1.0)`). Standardized logistic regression coefficients indicate how much each standard-deviation change in a feature alters the log-odds of a positive reuse prediction:

| Feature Name | Description | Trained Coefficient | Rank by Absolute Impact |
| :--- | :--- | :--- | :--- |
| `token_overlap_coef` | Szymkiewicz–Simpson containment ($|A \cap B| / \min(|A|, |B|)$) | **+0.6930** | 1 |
| `char_3gram_similarity` | Morphological character 3-gram Jaccard overlap | **+0.6494** | 2 |
| `token_jaccard` | Word token vocabulary intersection over union | **+0.5909** | 3 |
| `shared_4gram_count_log` | Count of shared contiguous phrases of length $\ge 4$ ($\log(1+N)$) | **+0.5417** | 4 |
| `length_ratio` | Word count ratio ($\min(L_a, L_b) / \max(L_a, L_b)$) | **-0.5404** | 5 |
| `tfidf_cosine` | TF-IDF unigram & bigram cosine similarity | **+0.4053** | 6 |
| `max_shared_phrase_len_log` | Length of longest matching phrase ($\log(1+L)$) | **-0.0170** | 7 |
| *(Intercept)* | Baseline bias term | **+0.3527** | — |

---

## 2. Feature Dominance Analysis: Is It Just TF-IDF?

**No single feature dominates the model.**
- In many naive similarity classifiers, TF-IDF cosine similarity receives a coefficient 5x–10x larger than other features, rendering the classifier a simple threshold on TF-IDF.
- Here, `tfidf_cosine` has a weight of **+0.4053**, ranking **6th out of 7 features** in absolute magnitude.
- The most influential positive signals are **containment (`token_overlap_coef`: +0.6930)**, **character 3-gram overlap (`char_3gram_similarity`: +0.6494)**, and **vocabulary overlap (`token_jaccard`: +0.5909)**.
- **Why this occurs:** In academic submissions, students who copy frequently embed an unaltered paragraph inside a longer submission, or make minor edits to word suffixes. Containment and subword character n-grams register this pattern much more strongly than whole-document TF-IDF cosine similarity.

---

## 3. Do the 3 Demo Pairs Actually Test the Model?

| Demo Pair | Lexical Similarity (TF-IDF) | Dominant Feature | Model Probability | Test Finding |
| :--- | :--- | :--- | :--- | :--- |
| **Near-identical** | 91.8% | High across all 7 features | 93.9% | Both TF-IDF and the classifier agree strongly; tests end-to-end detection of verbatim duplication. |
| **Partial-overlap** | 53.5% | Containment (68.8%) & 43-word shared passage | 65.8% | **Genuinely tests the model beyond pure TF-IDF.** Pure bag-of-words similarity is only 53.5%, but high containment and continuous span detection elevate the model's estimate to 65.8%. |
| **Independent** | 6.2% | Low across all 7 features | 6.0% | Both TF-IDF and classifier agree strongly on independent drafting. |

**Important Disclosure:**
When documents have identical structure and vocabulary (as in the near-identical pair), the model probability (~94%) is very close to the TF-IDF score (~92%). In such cases, the classifier's output closely tracks surface lexical overlap because the linear features are collinear. The application explicitly flags when model probability closely matches TF-IDF overlap.

---

## 4. What the Model Can and Cannot Do

### What the Model Can Do:
1. **Combine multiple lexical perspectives:** Integrates bag-of-words (TF-IDF), set overlap (Jaccard), containment (Szymkiewicz–Simpson), and contiguous phrase lengths into a single probability score.
2. **Detect embedded sections:** Catches instances where a shorter document is copied into a longer one, because `token_overlap_coef` has the highest positive coefficient (+0.6930).
3. **Prevent prompt leakage:** Evaluated using `GroupShuffleSplit` on assignment prompts, ensuring test metrics reflect cross-topic generalization rather than prompt memorization.

### What the Model CANNOT Do:
1. **Detect conceptual paraphrasing:** If students systematically substitute synonyms or translate across phrasing structures without retaining lexical overlap, the linear model will fail (false negative).
2. **Distinguish intentional collaboration from authorized templates:** Quoting standard laboratory instructions or textbook definitions yields high containment and Jaccard overlap, leading to false positives.
3. **Prove misconduct:** The model outputs a statistical similarity score for screening, never proof of wrongdoing.

### Empirical Limitation Warning:
The model was trained on 15 synthetic pairs and tested on 9 held-out pairs. Its held-out accuracy is **55.56%** (Confusion matrix: 3 TN, 2 FP, 2 FN, 2 TP). This performance underscores why automated machine learning decisions are inappropriate for academic integrity, and why human contextual review is mandatory.
