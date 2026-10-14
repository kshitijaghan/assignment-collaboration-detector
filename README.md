# Assignment Collaboration Detector

A clean, explainable, and transparent academic project designed to compare student assignment submissions, identify shared textual content, calculate lexical and token similarity scores, and present structured evidence for human pedagogical review.

> [!IMPORTANT]
> **Ethical Notice:** This application does **not** automatically accuse students of misconduct or plagiarism. Similarity scores are indicators to guide human evaluation. High lexical overlap can naturally arise from shared assignment prompts, canonical definitions, boilerplate code, or common citations.

---

## Key Features & App Flow

The application is streamlined into a single-page, non-technical interface that can be operated and understood in under 60 seconds:

1. **Header & Single Disclaimer:** Title, clear description, and one ethical reminder: *"Results are for human review — similarity is not proof of misconduct."*
2. **Pre-Loaded Demonstration Pairs:** One-click buttons to load hand-written demonstration pairs:
   * **Near-identical pair:** ~92% wording overlap; both lexical and classifier agree on reuse.
   * **Partial-overlap pair:** ~53% wording overlap; one shared ~40-word block, different intro and conclusion.
   * **Independent pair:** ~6% wording overlap; same topic, different wording, classifier agrees on independent.
   
   These are hand-written demonstration pairs, not samples of real student submissions.
3. **Dual Document Ingestion:** Supports `.txt`, `.pdf` (PyMuPDF), and `.docx` (python-docx) files.
4. **Compare Button:** Prominent action button enabled as soon as both assignments are loaded.
5. **Clear Results Display:**
   * **Colored summary band:** green (low overlap), amber (partial), or red (high).
   * **Three Score Cards:** Wording overlap (TF-IDF), Semantic similarity (or "Not enabled"), and Classifier estimate — each with plain-English descriptions.
   * **"Why this result" Paragraph:** Explainable summary referencing actual overlap numbers without accusatory jargon.
   * **Feature Table & Bar Chart:** Shows all 7 features the classifier uses, so users see it is not TF-IDF alone.
   * **"Shared phrases" Panel:** Side-by-side matching passages with matched spans highlighted in yellow.
   * **Downloadable Reports:** JSON, CSV, and Markdown formats containing full methodological details and ethical review notes.

Academic benchmarks, model evaluation metrics, dataset cards, and qualitative error analyses are kept in the `reports/` directory rather than cluttering the user screen.

---

## Technology Stack

* **Frontend & Dashboard:** Streamlit
* **Data Processing:** pandas, NumPy
* **Machine Learning & Text Vectorization:** scikit-learn
* **Document Text Extraction:** PyMuPDF (`pymupdf`), python-docx (`docx`)
* **Model Serialization:** joblib
* **Testing Suite:** pytest

---

## Project Structure

```text
assignment-collaboration-detector/
├── app.py                     # Main Streamlit web application
├── requirements.txt           # Dependency specification
├── README.md                  # Comprehensive project guide
├── .gitignore                 # Git ignore rules for virtualenvs and data
├── pytest.ini                 # Pytest environment configuration
├── data/
│   ├── raw/                   # Raw synthetic pairwise dataset
│   ├── curated/               # Curated and validated CSV dataset
│   ├── processed/             # Processed splits & feature caches
│   └── README.md              # Data documentation & schema
├── src/
│   ├── __init__.py
│   ├── document_parser.py     # TXT, PDF, and DOCX extractors
│   ├── text_preprocessing.py  # Normalization, tokenization, n-grams
│   ├── lexical_features.py    # TF-IDF, Jaccard, Overlap, Phrase search
│   ├── semantic_features.py   # Optional neural sentence embeddings
│   ├── prepare_data.py        # Dataset generator & integrity validation
│   ├── train_model.py         # Feature extraction & Logistic Regression
│   ├── evaluate_model.py      # Evaluation metrics & error analysis
│   ├── comparison_engine.py   # Unified comparison orchestrator
│   └── report_generator.py    # JSON, CSV, and Markdown report builder
├── models/
│   ├── classifier.joblib       # Serialized trained baseline pipeline
│   ├── evaluation_metrics.json # Test metrics and feature weights
│   └── README.md              # Model artifacts documentation
├── tests/
│   ├── sample_docs/           # Clean test fixtures (TXT, PDF, DOCX)
│   ├── test_document_parser.py # Document parser unit tests
│   ├── test_features.py        # Preprocessing & lexical feature tests
│   ├── test_data_validation.py # Dataset schema & integrity tests
│   └── test_predictions.py     # Model training & inference tests
├── reports/
│   ├── dataset_card.md        # Dataset provenance & category details
│   ├── model_card.md          # Model architecture, features & ethics
│   ├── evaluation_report.md   # Test split performance evaluation
│   ├── error_analysis.md      # False positive & false negative breakdown
│   └── limitations_summary.md # Honest statement of scope and limitations
└── docs/
    ├── project_architecture.md # System architecture & component flow
    └── methodology.md         # Mathematical formulas & algorithms
```

---

## Installation & Setup

### 1. Prerequisites
* Python 3.10 or higher.
* `pip` package manager.

### 2. Navigate to Project Directory
```bash
cd assignment-collaboration-detector
```

### 3. Create and Activate a Virtual Environment

**On Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**On macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Running the Application

Launch the Streamlit web dashboard:
```bash
python -m streamlit run app.py
```
After launching, open your browser to `http://localhost:8501`.

---

## Dataset Preparation & Model Training

### 1. Generate & Validate Dataset
```bash
python -m src.prepare_data
```

### 2. Train the Baseline Model
```bash
python -m src.train_model
```

### 3. Generate Evaluation & Error Reports
```bash
python -m src.evaluate_model
```

---

## Running Automated Tests

Run the complete pytest test suite:
```bash
python -m pytest -v
```

All 28 unit tests verify:
* TXT, PDF, and DOCX document extraction.
* Scanned PDF and empty document detection.
* Unsupported file format handling.
* Text normalization and tokenization.
* TF-IDF similarity and token overlap metrics.
* Shared contiguous phrase extraction with HTML highlighting.
* Dataset validation and duplicate prevention.
* Model training, saving, loading, and fallback behavior.
* Multi-format report generation (JSON, CSV, Markdown).

---

## Deployment to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Visit [share.streamlit.io](https://streamlit.io) and log in with GitHub.
3. Select your repository, branch (`main`), and set the main file path to `app.py`.
4. Click **Deploy**.

---

## Limitations & Human Review Protocol

* **Scanned Images:** Scanned PDFs without an OCR digital text layer cannot be parsed.
* **Paraphrase Sensitivity:** Lexical metrics may yield false negatives on heavily paraphrased submissions.
* **Template Boilerplate:** Shared assignment questions and lab templates can elevate similarity scores on entirely independent submissions.
* **Pedagogical Action:** Similarity scores are decision-support indicators. Final evaluations must be made by human educators considering assignment context.
