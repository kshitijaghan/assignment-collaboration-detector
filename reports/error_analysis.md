# Qualitative Error Analysis

This document analyzes the misclassifications made by the baseline model on the held-out test set to inform pedagogical review procedures.

## 1. Summary of Misclassifications
Total Test Pairs: 9
- Correct Predictions: 5
- Misclassifications: 4

## 2. Case-by-Case Breakdown of Test Pairs

### Pair P09_INDEPENDENT — Category: `independent_same_topic`
- **True Label:** Independent (0)
- **Model Output:** Predicted Independent (0) (Probability: 6.23%)
- **Status:** `CORRECT` 
- **Topic Prompt:** `PROMPT_BIO_ENERGY`
- **Text A Preview:** *"Photosynthesis occurs within the chloroplasts of plant cells, converting sunlight, water, and carbon dioxide into glucose and oxygen. Light-..."*
- **Text B Preview:** *"Cellular respiration takes place in the mitochondria of eukaryotic organisms, breaking down organic molecules to yield ATP. The metabolic pa..."*

---
### Pair P10_PARTIAL — Category: `partial_shared`
- **True Label:** Known Reuse (1)
- **Model Output:** Predicted Reuse (1) (Probability: 90.41%)
- **Status:** `CORRECT` 
- **Topic Prompt:** `PROMPT_BIO_ENERGY`
- **Text A Preview:** *"Photosynthesis occurs within the chloroplasts of plant cells, converting sunlight, water, and carbon dioxide into glucose and oxygen. Light-..."*
- **Text B Preview:** *"During laboratory experimentation, photosynthesis occurs within the chloroplasts of plant cells, converting sunlight, water, and carbon diox..."*

---
### Pair P11_PARAPHRASED — Category: `paraphrased`
- **True Label:** Known Reuse (1)
- **Model Output:** Predicted Independent (0) (Probability: 43.50%)
- **Status:** `MISCLASSIFIED` **[FALSE NEGATIVE]** Reused submission missed by lexical baseline.
- **Topic Prompt:** `PROMPT_BIO_ENERGY`
- **Text A Preview:** *"Photosynthesis occurs within the chloroplasts of plant cells, converting sunlight, water, and carbon dioxide into glucose and oxygen. Light-..."*
- **Text B Preview:** *"Inside plant chloroplasts, photosynthesis converts solar energy, H2O, and CO2 into glucose sugars and molecular oxygen. Within thylakoid mem..."*

---
### Pair P12_COMMON_TEMPLATE — Category: `common_template_definition`
- **True Label:** Independent (0)
- **Model Output:** Predicted Reuse (1) (Probability: 73.52%)
- **Status:** `MISCLASSIFIED` **[FALSE POSITIVE]** Independent submission mistakenly flagged as reuse.
- **Topic Prompt:** `PROMPT_BIO_ENERGY`
- **Text A Preview:** *"BIOLOGY 101 LAB REPORT: ENERGY CYCLES. Equation: 6CO2 + 6H2O + light -> C6H12O6 + 6O2. Hypothesis: Increasing light distance decreases photo..."*
- **Text B Preview:** *"BIOLOGY 101 LAB REPORT: ENERGY CYCLES. Equation: 6CO2 + 6H2O + light -> C6H12O6 + 6O2. Hypothesis: Elevated sodium bicarbonate concentration..."*

---
### Pair P19_UNRELATED — Category: `unrelated`
- **True Label:** Independent (0)
- **Model Output:** Predicted Independent (0) (Probability: 7.08%)
- **Status:** `CORRECT` 
- **Topic Prompt:** `PROMPT_UNRELATED_2`
- **Text A Preview:** *"The four foundational pillars of Object-Oriented Programming (OOP) are Encapsulation, Abstraction, Inheritance, and Polymorphism. Encapsulat..."*
- **Text B Preview:** *"Cellular respiration takes place in the mitochondria of eukaryotic organisms, breaking down organic molecules to yield ATP through glycolysi..."*

---
### Pair P21_SORTING_EXACT — Category: `exact_reuse`
- **True Label:** Known Reuse (1)
- **Model Output:** Predicted Reuse (1) (Probability: 97.83%)
- **Status:** `CORRECT` 
- **Topic Prompt:** `PROMPT_SORTING`
- **Text A Preview:** *"QuickSort is a divide-and-conquer algorithm that selects a pivot element and partitions the array into sub-arrays of elements less than and ..."*
- **Text B Preview:** *"QuickSort is a divide-and-conquer algorithm that selects a pivot element and partitions the array into sub-arrays of elements less than and ..."*

---
### Pair P22_SORTING_INDEP — Category: `independent_same_topic`
- **True Label:** Independent (0)
- **Model Output:** Predicted Independent (0) (Probability: 18.54%)
- **Status:** `CORRECT` 
- **Topic Prompt:** `PROMPT_SORTING`
- **Text A Preview:** *"QuickSort is a divide-and-conquer algorithm that selects a pivot element and partitions the array into sub-arrays of elements less than and ..."*
- **Text B Preview:** *"MergeSort guarantees an O(n log n) time complexity across best, average, and worst cases by recursively halving the list and merging sorted ..."*

---
### Pair P23_SORTING_PARAPHRASE — Category: `paraphrased`
- **True Label:** Known Reuse (1)
- **Model Output:** Predicted Independent (0) (Probability: 14.94%)
- **Status:** `MISCLASSIFIED` **[FALSE NEGATIVE]** Reused submission missed by lexical baseline.
- **Topic Prompt:** `PROMPT_SORTING`
- **Text A Preview:** *"MergeSort guarantees an O(n log n) time complexity across best, average, and worst cases by recursively halving the list and merging sorted ..."*
- **Text B Preview:** *"MergeSort ensures O(n log n) running time in best, worst, and average scenarios by repeatedly splitting arrays in two and recombining them. ..."*

---
### Pair P24_TEMPLATE_SORTING — Category: `common_template_definition`
- **True Label:** Independent (0)
- **Model Output:** Predicted Reuse (1) (Probability: 74.43%)
- **Status:** `MISCLASSIFIED` **[FALSE POSITIVE]** Independent submission mistakenly flagged as reuse.
- **Topic Prompt:** `PROMPT_SORTING`
- **Text A Preview:** *"Assignment 4: Sorting Benchmark. Purpose: Compare sorting algorithms under varied input sizes. In our benchmark, QuickSort sorted 10,000 ran..."*
- **Text B Preview:** *"Assignment 4: Sorting Benchmark. Purpose: Compare sorting algorithms under varied input sizes. In our benchmark, MergeSort completed the 10,..."*

---
## 3. Systematic Failure Modes and Mitigation Strategies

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
