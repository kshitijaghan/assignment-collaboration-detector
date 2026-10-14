# Dataset Card: Synthetic Academic Collaboration Dataset

## 1. Dataset Description
- **Dataset Name:** Synthetic Academic Collaboration Dataset (v1.0.0)
- **Primary Purpose:** Pipeline validation, feature extraction benchmarking, and baseline classifier development for the Assignment Collaboration Detector application.
- **Data Modality:** Text pairs (English prose and code-adjacent technical text).
- **Synthetic Origin Notice:** This dataset was synthetically authored for this solo academic project. It does **not** contain real student submissions, proprietary homework files, or institutional records.

## 2. Dataset Structure & Schema
The dataset consists of pairwise text records with the following attributes:

| Field | Type | Description |
| :--- | :--- | :--- |
| `pair_id` | String | Unique record identifier (e.g., `P01_EXACT`, `P08_COMMON_TEMPLATE`). |
| `source_prompt_id` | String | Identifier for the assignment question or topic domain. |
| `category` | String | Subtype classification (see Section 3). |
| `label` | Integer | Binary target: `1` for constructed reuse / collaboration, `0` for independent work. |
| `text_a` | String | Complete text of first assignment submission. |
| `text_b` | String | Complete text of second assignment submission. |

## 3. Categories Represented
The dataset specifically incorporates edge cases that commonly challenge academic similarity engines:

1. **`exact_reuse` (Label 1):** Unaltered duplicates where text_a and text_b are identical.
2. **`near_exact` (Label 1):** Duplicates containing minor whitespace or typographic adjustments.
3. **`partial_shared` (Label 1):** Submissions where core analysis paragraphs were copied while introductions or conclusions differ.
4. **`paraphrased` (Label 1):** Texts conveying identical semantic points with active synonym substitution and altered phrasing.
5. **`independent_same_topic` (Label 0):** Unrelated students independently answering the same assignment prompt.
6. **`common_template_definition` (Label 0):** Submissions sharing instructor boilerplate instructions, questions, or textbook definitions (a frequent source of false positives).
7. **`unrelated` (Label 0):** Submissions from completely different academic disciplines.

## 4. Validation & Quality Checks
All dataset updates must satisfy automated schema constraints enforced in `src/prepare_data.py`:
- No null, empty, or whitespace-only texts.
- Strictly binary labels ($y \in \{0, 1\}$).
- Absence of duplicate text pairs.
- Minimum representation across both positive and negative classes.

## 5. Limitations
- **Synthetic Simplicity:** Synthetic pairs are shorter and cleaner than messy real-world semester assignments.
- **Language Coverage:** Currently limited to English academic prose.
- **Generalization Warning:** Strong performance on this synthetic dataset does not constitute evidence of equivalent performance on genuine student submissions.

## 6. Pre-loaded Demonstration Pairs (Honest Benchmarks)
The application includes three genuine, verified pre-loaded test pairs:

### A. Near-Identical Pair
- **Topic:** QuickSort divide-and-conquer implementation.
- **Characteristics:** Exact matching algorithmic explanation with minor word variations at the conclusion ("execution time on arrays of random integers" vs "runtime on arrays of random numbers").
- **Measured Lexical Similarity:** **91.77%** (Target: $\ge 90\%$).
- **Model Assessment:** **Elevated similarity** (Class 1, probability 93.9%).
- **Purpose:** Verifies that extensive word-for-word duplication is reliably detected and flagged.

### B. Partial-Overlap Pair
- **Topic:** QuickSort analysis with distinct introductory and concluding prose.
- **Characteristics:** Different introductory paragraphs ("Introduction: Sorting algorithms are fundamental..." vs "Background: Software engineering applications require...") flanking an identical 43-word core analysis paragraph.
- **Measured Lexical Similarity:** **53.47%** (Target: $40\% - 70\%$).
- **Model Assessment:** **Elevated similarity** (Class 1, probability 65.8%).
- **Purpose:** Demonstrates containment and contiguous shared phrase detection when text reuse is embedded in otherwise independent work.

### C. Independent Pair
- **Topic:** Comparison of algorithmic sorting techniques (QuickSort vs MergeSort).
- **Characteristics:** Two completely independent student submissions addressing sorting algorithm runtimes, using distinct vocabularies, concepts, and structures.
- **Measured Lexical Similarity:** **6.17%** (Target: $< 30\%$).
- **Model Assessment:** **Independent pattern** (Class 0, probability 6.0%).
- **Purpose:** Verifies that genuine independent student work on related topics is not falsely flagged.

