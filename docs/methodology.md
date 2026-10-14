# Methodology: Assignment Collaboration Detection

## 1. Document Extraction & Normalization
Digital document processing follows a multi-tiered extraction strategy:
- **Plain Text (`.txt`):** Decoded with fallback across UTF-8, UTF-8-sig, and Latin-1.
- **Portable Document Format (`.pdf`):** Ingested via PyMuPDF. Page-by-page digital text stream extraction. Scanned PDFs with 0 extractable text characters are identified and reported as unsupported rather than failing silently.
- **Word Documents (`.docx`):** Extracted via `python-docx`. Paragraphs and embedded table contents are extracted.
- **Text Normalization:**
  - Standardizes Unicode characters via NFKC normalization.
  - Normalizes directional quotes (`‘`, `’`, `“`, `”`) to standard ASCII quotes.
  - Collapses runs of whitespace, newlines, and tabs into single spaces.
  - Converts text to lowercase for lexical comparison while retaining casing for display previews.

---

## 2. Lexical Similarity Metrics

### A. TF-IDF Cosine Similarity
Calculates directional alignment between document vectors in high-dimensional term space:
$$\text{Cosine Similarity} = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$$
- **N-gram Range:** Unigrams and bigrams $(1, 2)$.
- **Sublinear Term Frequency:** Scaled as $1 + \log(\text{tf})$ to dampen the influence of high-frequency repetitive words.

### B. Token Overlap Metrics
Evaluates set-theoretic overlap of unique token vocabularies:
- **Jaccard Similarity:**
  $$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$
- **Overlap Coefficient (Szymkiewicz–Simpson):**
  $$\text{Overlap}(A, B) = \frac{|A \cap B|}{\min(|A|, |B|)}$$
  *Rationale:* Measures containment. If a short 100-word submission was lifted in its entirety into a 1,000-word submission, the Overlap Coefficient will correctly indicate 100% containment, whereas standard Jaccard would register only 10%.

---

## 3. Contiguous Shared Phrase Detection
- Identifies exact matching sequences of at least $k$ words ($k \ge 4$ by default).
- Uses a top-down sliding window n-gram matching approach.
- **Sub-phrase Deduplication:** Suppresses smaller subsets already contained within longer continuous phrases to provide concise evidence for reviewers.

---

## 4. Supervised Baseline Classification
To assist human review without black-box opacity, the system trains a regularized **Logistic Regression** model on 7 relational features:
1. TF-IDF Cosine Similarity
2. Jaccard Token Overlap
3. Overlap Coefficient (Containment)
4. Length Ratio $\min(L_a, L_b)/\max(L_a, L_b)$
5. $\log(1 + \text{Shared 4-gram Count})$
6. $\log(1 + \text{Max Shared Phrase Length})$
7. Character 3-gram Morphological Overlap

### Group-Stratified Splitting
To prevent data leakage, dataset pairs are partitioned using `GroupShuffleSplit` on `source_prompt_id`. This guarantees that assignment prompts evaluated in testing are completely unseen during training.

---

## 5. Pedagogical Review Framework
Automated tools must strictly serve as decision-support instruments. Reviewers must investigate:
- Did the overlap stem from the assignment prompt?
- Are the matching phrases canonical formulas, standard definitions, or references?
- Does the structural organization of independent reasoning differ?
