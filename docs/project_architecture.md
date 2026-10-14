# Project Architecture: Assignment Collaboration Detector

## Overview
The **Assignment Collaboration Detector** is structured as a modular Python application designed for maintainability, explainability, and straightforward demonstration.

```mermaid
flowchart TD
    subgraph UI ["Presentation Layer (Streamlit)"]
        A[app.py]
    end

    subgraph Core ["Orchestration & Business Logic (src/)"]
        B[comparison_engine.py]
        C[report_generator.py]
    end

    subgraph Parsers ["Document Extraction Layer"]
        D1[TXT Parser]
        D2[PDF Parser via PyMuPDF]
        D3[DOCX Parser via python-docx]
    end

    subgraph Analysis ["Analysis & Feature Pipeline"]
        E1[text_preprocessing.py]
        E2[lexical_features.py: TF-IDF & Overlap]
        E3[semantic_features.py: Optional Embeddings]
        E4[train_model.py: Logistic Regression Baseline]
    end

    subgraph Storage ["Artifacts & Models"]
        M1[models/classifier.joblib]
        M2[models/evaluation_metrics.json]
        M3[data/curated/dataset.csv]
    end

    A --> B
    B --> D1 & D2 & D3
    B --> E1
    E1 --> E2 & E3
    B --> E4
    E4 -.-> M1 & M2
    B --> C
    C --> A
```

## Module Responsibilities

| Module | Core Purpose |
| :--- | :--- |
| `app.py` | Streamlit interactive UI. Handles uploads, sample selection, score cards, dataframes, and download triggers. |
| `src/document_parser.py` | Extracts text from TXT, PDF, and DOCX. Detects scanned/unreadable files and unsupported formats. |
| `src/text_preprocessing.py` | Normalizes unicode, standardizes punctuation and casing, tokenizes words, and extracts n-grams. |
| `src/lexical_features.py` | Computes TF-IDF cosine similarity, Jaccard token overlap, overlap coefficient, and extracts contiguous shared phrases. |
| `src/semantic_features.py` | Optional sentence embedding module with lazy loading and honest status reporting. |
| `src/prepare_data.py` | Generates and validates synthetic dataset with edge cases (exact, partial, paraphrased, independent, boilerplate). |
| `src/train_model.py` | Extracts 7 explainable pairwise features, executes group-stratified train/test split, and trains Logistic Regression baseline. |
| `src/evaluate_model.py` | Runs detailed error analysis on held-out test split and writes Markdown reports. |
| `src/comparison_engine.py` | Orchestrates end-to-end comparison, ensuring lexical similarity works independently of classifier presence. |
| `src/report_generator.py` | Produces downloadable evidence reports in JSON, CSV, and Markdown formats. |

## Design Principles
1. **Separation of Concerns:** Business logic and feature computation are strictly separated from Streamlit UI code, enabling comprehensive unit testing.
2. **Graceful Fallbacks:** If machine learning models or optional semantic packages are absent, lexical features continue executing without failure.
3. **No Fabricated Data:** The system never shows synthetic or mock numbers as real predictions.
