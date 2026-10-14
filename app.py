"""
app.py

Assignment Collaboration Detector
A clean, focused tool for comparing student assignments with transparent,
explainable evidence for human review.
"""

import os
import streamlit as st
import pandas as pd

from src.comparison_engine import ComparisonEngine, DocumentParsingError
from src.report_generator import (
    generate_csv_report,
    generate_json_report,
    generate_markdown_report,
    generate_html_report,
)


# Page configuration
st.set_page_config(
    page_title="Assignment Collaboration Detector",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------- Global styling ----------
st.markdown(
    """
    <style>
    /* Base typography */
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                     "Helvetica Neue", Arial, sans-serif;
    }

    /* Tighten the default top padding */
    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }

    /* Hero header */
    .hero {
        background: linear-gradient(135deg, #1e3a8a 0%, #3730a3 100%);
        color: #ffffff;
        padding: 1.6rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.4rem;
        box-shadow: 0 4px 14px rgba(30, 58, 138, 0.18);
    }
    .hero h1 {
        margin: 0 0 0.3rem 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: #ffffff !important;
        letter-spacing: -0.01em;
    }
    .hero p {
        margin: 0;
        font-size: 0.98rem;
        line-height: 1.55;
        color: #e0e7ff;
    }
    .hero .disclaimer {
        margin-top: 0.7rem;
        font-size: 0.85rem;
        color: #c7d2fe;
        border-top: 1px solid rgba(255,255,255,0.18);
        padding-top: 0.6rem;
    }

    /* Section headers with numbered badge */
    .section-header {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        font-size: 1.15rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.6rem;
        margin-bottom: 1rem;
    }
    .section-header .num {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 28px;
        height: 28px;
        border-radius: 50%;
        background-color: #eef2ff;
        color: #3730a3;
        font-size: 0.85rem;
        font-weight: 700;
        border: 1px solid #c7d2fe;
    }
    .section-header .label {
        padding-bottom: 0.35rem;
        border-bottom: 2px solid #e2e8f0;
        flex-grow: 1;
    }

    /* Summary band */
    .summary-band {
        padding: 1.1rem 1.3rem;
        border-radius: 10px;
        margin-bottom: 1.2rem;
        font-size: 1.02rem;
        line-height: 1.55;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
    }
    .band-green { background-color: #ecfdf5; border-left: 5px solid #10b981; color: #064e3b; }
    .band-amber { background-color: #fffbeb; border-left: 5px solid #f59e0b; color: #78350f; }
    .band-red   { background-color: #fef2f2; border-left: 5px solid #dc2626; color: #7f1d1d; }

    /* Inline error */
    .inline-error {
        display: block;
        background-color: #fef2f2;
        color: #991b1b;
        font-size: 0.92rem;
        font-weight: 500;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        border-left: 4px solid #dc2626;
        margin-top: 0.6rem;
    }

    /* Loaded-file badge */
    .loaded-badge {
        display: inline-block;
        background-color: #eef2ff;
        color: #3730a3;
        border: 1px solid #c7d2fe;
        border-radius: 6px;
        padding: 3px 10px;
        font-size: 0.82rem;
        font-weight: 500;
        margin-top: 0.4rem;
    }

    /* Match card */
    .match-card {
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.9rem 1.15rem;
        margin-bottom: 0.85rem;
        background-color: #fbfcfe;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .match-label {
        font-size: 0.78rem;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }
    .match-text {
        font-size: 0.94rem;
        color: #1e293b;
        line-height: 1.65;
        margin-bottom: 0.35rem;
    }
    .match-text strong {
        color: #3730a3;
        font-weight: 600;
    }

    /* Metric card polish */
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    div[data-testid="stMetric"] label {
        color: #475569 !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-weight: 700 !important;
    }

    /* Button polish */
    .stButton > button {
        border-radius: 8px !important;
        font-weight: 500 !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button[kind="primary"] {
        background-color: #3730a3 !important;
        border-color: #3730a3 !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #312e81 !important;
        border-color: #312e81 !important;
    }

    /* Download buttons */
    .stDownloadButton > button {
        border-radius: 8px !important;
        font-weight: 500 !important;
        border: 1px solid #c7d2fe !important;
        background-color: #ffffff !important;
        color: #3730a3 !important;
    }
    .stDownloadButton > button:hover {
        background-color: #eef2ff !important;
        border-color: #3730a3 !important;
    }

    /* Info block for "Why this result" */
    div[data-testid="stAlert"] {
        border-radius: 10px !important;
        border-left-width: 4px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_engine():
    """Initializes and caches the ComparisonEngine."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "models", "classifier.joblib")
    metrics_path = os.path.join(base_dir, "models", "evaluation_metrics.json")
    return ComparisonEngine(model_path=model_path, metrics_path=metrics_path)


engine = get_engine()

# Demonstration pairs (hand-written to illustrate three clear cases)
DEMO_PAIRS = {
    "near_identical": {
        "name_a": "demo_near_identical_a.txt",
        "name_b": "demo_near_identical_b.txt",
        "text_a": (
            "QuickSort is a divide-and-conquer algorithm that selects a pivot element "
            "and partitions the array into sub-arrays of elements less than and greater than the pivot. "
            "Its average-case time complexity is O(n log n), but poor pivot selection can degrade worst-case "
            "performance to O(n^2). In our experiment, we implemented QuickSort in Python and verified execution "
            "time on arrays of random integers."
        ),
        "text_b": (
            "QuickSort is a divide-and-conquer algorithm that selects a pivot element "
            "and partitions the array into sub-arrays of elements less than and greater than the pivot. "
            "Its average-case time complexity is O(n log n), but poor pivot selection can degrade worst-case "
            "performance to O(n^2). In our experiment, we implemented QuickSort in Python and verified runtime "
            "on arrays of random numbers."
        ),
    },
    "partial_overlap": {
        "name_a": "demo_partial_overlap_a.txt",
        "name_b": "demo_partial_overlap_b.txt",
        "text_a": (
            "Introduction:\n"
            "Sorting algorithms are fundamental to computer science and data structures.\n"
            "QuickSort is a divide-and-conquer algorithm that selects a pivot element and partitions "
            "the array into sub-arrays of elements less than and greater than the pivot. Its average-case "
            "time complexity is O(n log n), but poor pivot selection can degrade worst-case performance to O(n^2).\n"
            "Our implementation in Python uses median-of-three pivoting to avoid pathological inputs."
        ),
        "text_b": (
            "Background:\n"
            "Software engineering applications require predictable and fast sorting routines.\n"
            "QuickSort is a divide-and-conquer algorithm that selects a pivot element and partitions "
            "the array into sub-arrays of elements less than and greater than the pivot. Its average-case "
            "time complexity is O(n log n), but poor pivot selection can degrade worst-case performance to O(n^2).\n"
            "In contrast, our team evaluated dual-pivot approaches and measured recursion overhead on arrays of 50,000 items."
        ),
    },
    "independent": {
        "name_a": "demo_independent_a.txt",
        "name_b": "demo_independent_b.txt",
        "text_a": (
            "QuickSort is a divide-and-conquer sorting technique that selects a central pivot and recursively "
            "partitions elements into smaller and larger partitions. It achieves average runtime of O(n log n) "
            "and sorts elements in place without requiring extra heap allocation."
        ),
        "text_b": (
            "MergeSort operates by recursively splitting the unsorted list into halves until individual elements "
            "remain, then repeatedly merges adjacent sublists in sorted order. While it guarantees worst-case "
            "O(n log n) runtime, it demands O(n) auxiliary memory for buffer arrays."
        ),
    },
}


def set_demo(key: str):
    """Loads a demo pair into session state."""
    st.session_state["loaded_pair_key"] = key
    st.session_state["demo_text_a"] = DEMO_PAIRS[key]["text_a"]
    st.session_state["demo_text_b"] = DEMO_PAIRS[key]["text_b"]
    st.session_state["demo_name_a"] = DEMO_PAIRS[key]["name_a"]
    st.session_state["demo_name_b"] = DEMO_PAIRS[key]["name_b"]
    st.session_state.pop("comparison_result", None)


def section_header(num: str, title: str) -> None:
    """Renders a numbered section header."""
    st.markdown(
        f'<div class="section-header">'
        f'<span class="num">{num}</span>'
        f'<span class="label">{title}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ==============================================================================
# [1] HERO HEADER
# ==============================================================================
st.markdown(
    """
    <div class="hero">
      <h1>⚖️ Assignment Collaboration Detector</h1>
      <p>Compare two student submissions side by side. Review the shared wording,
      inspect the matching passages, and see the classifier's estimate — all on one page.</p>
      <div class="disclaimer">
        Results are for human review — similarity is not proof of misconduct.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# [2] TRY A DEMO
# ==============================================================================
section_header("1", "Try a demo pair")
btn_col1, btn_col2, btn_col3 = st.columns(3)

with btn_col1:
    if st.button("Near-identical pair", use_container_width=True):
        set_demo("near_identical")

with btn_col2:
    if st.button("Partial-overlap pair", use_container_width=True):
        set_demo("partial_overlap")

with btn_col3:
    if st.button("Independent pair", use_container_width=True):
        set_demo("independent")

st.caption(
    "These three hand-written pairs illustrate the three main cases: "
    "near-identical wording, one shared section, and independent work on the same topic."
)
st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# [3] COMPARE YOUR OWN
# ==============================================================================
section_header("2", "Compare your own assignments")
up_col_a, up_col_b = st.columns(2)

with up_col_a:
    st.markdown("**Assignment A**")
    uploaded_file_a = st.file_uploader(
        "Upload Assignment A (.txt, .pdf, .docx)",
        type=["txt", "pdf", "docx"],
        key="uploader_file_a",
        label_visibility="collapsed",
    )

with up_col_b:
    st.markdown("**Assignment B**")
    uploaded_file_b = st.file_uploader(
        "Upload Assignment B (.txt, .pdf, .docx)",
        type=["txt", "pdf", "docx"],
        key="uploader_file_b",
        label_visibility="collapsed",
    )

# Resolve active documents
doc_a_source = None
doc_b_source = None
doc_a_name = None
doc_b_name = None

if uploaded_file_a is not None:
    doc_a_source = uploaded_file_a
    doc_a_name = uploaded_file_a.name
elif st.session_state.get("demo_text_a"):
    doc_a_source = st.session_state["demo_text_a"].encode("utf-8")
    doc_a_name = st.session_state["demo_name_a"]
    with up_col_a:
        st.markdown(f'<div class="loaded-badge">Pre-loaded: {doc_a_name}</div>', unsafe_allow_html=True)

if uploaded_file_b is not None:
    doc_b_source = uploaded_file_b
    doc_b_name = uploaded_file_b.name
elif st.session_state.get("demo_text_b"):
    doc_b_source = st.session_state["demo_text_b"].encode("utf-8")
    doc_b_name = st.session_state["demo_name_b"]
    with up_col_b:
        st.markdown(f'<div class="loaded-badge">Pre-loaded: {doc_b_name}</div>', unsafe_allow_html=True)

both_loaded = (doc_a_source is not None) and (doc_b_source is not None)

st.markdown("<br>", unsafe_allow_html=True)
compare_button = st.button(
    "🔍  Compare Assignments",
    type="primary",
    disabled=not both_loaded,
    use_container_width=True,
)

if compare_button:
    try:
        with st.spinner("Analyzing documents..."):
            result = engine.compare_documents(
                file_a_source=doc_a_source,
                file_b_source=doc_b_source,
                filename_a=doc_a_name or "Assignment_A.txt",
                filename_b=doc_b_name or "Assignment_B.txt",
                min_phrase_words=4,
            )
            st.session_state["comparison_result"] = result
    except DocumentParsingError as e:
        st.markdown(f'<span class="inline-error">Error reading document: {str(e)}</span>', unsafe_allow_html=True)
    except Exception as e:
        st.markdown(f'<span class="inline-error">Unexpected error during comparison: {str(e)}</span>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# [4] RESULTS
# ==============================================================================
if "comparison_result" in st.session_state:
    res = st.session_state["comparison_result"]
    lex = res["lexical_similarity"]
    sem = res["semantic_similarity"]
    ma = res["model_assessment"]

    section_header("3", "Results")

    st.caption(
        f"Comparing **{res['filename_a']}** ({res['stats_a']['word_count']} words) "
        f"and **{res['filename_b']}** ({res['stats_b']['word_count']} words)"
    )

    # ------ Summary band ------
    lex_pct = lex["tfidf_cosine_pct"]
    if lex_pct >= 75:
        band_class = "band-red"
        band_msg = (
            f"<strong>High overlap detected.</strong> "
            f"{lex_pct:.1f}% of the wording matches. Review the shared passages below before drawing any conclusion."
        )
    elif lex_pct >= 35:
        band_class = "band-amber"
        band_msg = (
            f"<strong>Partial overlap.</strong> "
            f"{lex_pct:.1f}% of the wording matches — some sections are shared, others differ. "
            f"Check whether the shared parts are common definitions or genuine overlap."
        )
    else:
        band_class = "band-green"
        band_msg = (
            f"<strong>Low overlap.</strong> "
            f"Only {lex_pct:.1f}% of the wording matches. The documents appear to be independently written."
        )

    st.markdown(f'<div class="summary-band {band_class}">{band_msg}</div>', unsafe_allow_html=True)

    # ------ Score cards (semantic card hidden when unavailable) ------
    semantic_available = sem.get("is_available") and sem.get("score") is not None

    if semantic_available:
        sc1, sc2, sc3 = st.columns(3)
    else:
        sc1, sc2 = st.columns(2)

    with sc1:
        st.metric(label="Wording overlap (TF-IDF)", value=f"{lex_pct:.1f}%")
        st.caption("How much the exact wording overlaps.")

    if semantic_available:
        with sc2:
            st.metric(label="Semantic similarity", value=f"{sem['score'] * 100:.1f}%")
            st.caption("How similar the meaning appears to be.")
        with sc3:
            if ma.get("is_available") and ma.get("probability") is not None:
                prob_pct = ma["probability"] * 100
                label = "Reuse pattern" if ma["prediction"] == 1 else "Independent pattern"
                st.metric(label=f"Classifier — {label}", value=f"{prob_pct:.0f}%")
                st.caption("Experimental — uses all 7 features, not a verdict.")
            else:
                st.metric(label="Classifier estimate", value="Not available")
                st.caption("Model is not loaded.")
    else:
        with sc2:
            if ma.get("is_available") and ma.get("probability") is not None:
                prob_pct = ma["probability"] * 100
                label = "Reuse pattern" if ma["prediction"] == 1 else "Independent pattern"
                st.metric(label=f"Classifier — {label}", value=f"{prob_pct:.0f}%")
                st.caption("Experimental — uses all 7 features, not a verdict.")
            else:
                st.metric(label="Classifier estimate", value="Not available")
                st.caption("Model is not loaded.")

    st.markdown("<br>", unsafe_allow_html=True)

    # ------ Why this result ------
    st.markdown("##### Why this result")
    st.info(res.get("plain_explanation", ""))

    st.markdown("<br>", unsafe_allow_html=True)

    # ------ Feature table ------
    st.markdown("##### What the classifier looked at")
    st.caption(
        "These are the 7 features the classifier uses to make its estimate. "
        "The model does not use TF-IDF alone — it weighs all of them together."
    )

    char_sim_value = "N/A"
    if ma.get("feature_vector"):
        char_sim_value = f"{ma['feature_vector'].get('char_3gram_similarity', 0) * 100:.1f} %"

    feature_rows = [
        {"Feature": "Wording overlap (TF-IDF cosine)", "Value": f"{lex['tfidf_cosine_pct']:.1f} %",
         "What it means": "Weighted overlap of word and 2-word phrases."},
        {"Feature": "Shared vocabulary (Jaccard)", "Value": f"{lex['jaccard_token_overlap_pct']:.1f} %",
         "What it means": "Proportion of shared unique words across both documents."},
        {"Feature": "Containment (overlap coefficient)", "Value": f"{lex['overlap_coefficient_pct']:.1f} %",
         "What it means": "How much of the shorter document appears inside the longer one."},
        {"Feature": "Longest shared passage", "Value": f"{res.get('longest_shared_phrase_words', 0)} words",
         "What it means": "Length of the longest continuous matching phrase."},
        {"Feature": "Number of shared passages", "Value": str(res.get("shared_phrase_count", 0)),
         "What it means": "How many distinct matching blocks were found."},
        {"Feature": "Document length ratio", "Value": f"{res.get('doc_length_ratio', 1.0):.2f}",
         "What it means": "Ratio of shorter to longer document. 1.0 = equal length."},
        {"Feature": "Character 3-gram similarity", "Value": char_sim_value,
         "What it means": "Sub-word overlap. Catches minor spelling/wording changes."},
    ]
    st.dataframe(
        pd.DataFrame(feature_rows),
        use_container_width=True,
        hide_index=True,
    )

    # ------ Feature bar chart ------
    if ma.get("feature_vector"):
        st.markdown("###### Visual summary of the classifier's inputs")
        fv = ma["feature_vector"]
        chart_data = pd.DataFrame({
            "Feature": [
                "Wording overlap (TF-IDF)",
                "Shared vocabulary (Jaccard)",
                "Containment",
                "Char 3-gram similarity",
                "Length ratio",
            ],
            "Value": [
                fv.get("tfidf_cosine", 0),
                fv.get("token_jaccard", 0),
                fv.get("token_overlap_coef", 0),
                fv.get("char_3gram_similarity", 0),
                fv.get("length_ratio", 0),
            ],
        })
        st.bar_chart(chart_data.set_index("Feature"), height=240)

    if ma.get("is_available") and ma.get("probability") is not None:
        raw_tfidf = lex.get("tfidf_cosine_raw", 0.0)
        raw_prob = ma["probability"]
        if abs(raw_prob - raw_tfidf) <= 0.05:
            st.caption(
                "ℹ️ The classifier's estimate closely matches the wording overlap here. "
                "That's expected when documents are near-identical — all features point the same direction."
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ------ Shared phrases ------
    st.markdown("##### Shared phrases")
    shared_phrases = res.get("shared_phrases", [])

    if shared_phrases:
        top_matches = shared_phrases[:5]
        for idx, match in enumerate(top_matches, start=1):
            st.markdown(
                f'<div class="match-card">'
                f'<div class="match-label">Match #{idx} — {match["word_count"]} words</div>'
                f'<div class="match-text"><strong>Assignment A:</strong> {match.get("snippet_a", match["phrase"])}</div>'
                f'<div class="match-text"><strong>Assignment B:</strong> {match.get("snippet_b", match["phrase"])}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        if len(shared_phrases) > 5:
            st.caption(f"…and {len(shared_phrases) - 5} shorter matches (download report for full list).")
    else:
        st.info("No continuous shared phrases of 4 or more words detected.")

    st.markdown("<br>", unsafe_allow_html=True)

    # ------ Downloads ------
    st.markdown("##### Download comparison report")
    st.caption(
        "The HTML report is the most complete: it contains the full text of both "
        "assignments with matched phrases highlighted."
    )

    html_data = generate_html_report(res)
    json_data = generate_json_report(res)
    csv_data = generate_csv_report(res)
    md_data = generate_markdown_report(res)

    safe_name_a = res["filename_a"].rsplit(".", 1)[0]
    safe_name_b = res["filename_b"].rsplit(".", 1)[0]
    base_filename = f"report_{safe_name_a}_{safe_name_b}"

    dl_col1, dl_col2, dl_col3, dl_col4 = st.columns(4)

    with dl_col1:
        st.download_button(
            label="📄 HTML (full text)",
            data=html_data,
            file_name=f"{base_filename}.html",
            mime="text/html",
            use_container_width=True,
        )

    with dl_col2:
        st.download_button(
            label="📋 JSON",
            data=json_data,
            file_name=f"{base_filename}.json",
            mime="application/json",
            use_container_width=True,
        )

    with dl_col3:
        st.download_button(
            label="📊 CSV",
            data=csv_data,
            file_name=f"{base_filename}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with dl_col4:
        st.download_button(
            label="📝 Markdown",
            data=md_data,
            file_name=f"{base_filename}.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# [5] ABOUT THIS TOOL
# ==============================================================================
with st.expander("About this tool", expanded=False):
    st.write(
        "The Assignment Collaboration Detector compares two documents using "
        "seven explainable features: wording overlap (TF-IDF), shared vocabulary (Jaccard), "
        "containment, longest shared passage, number of shared passages, document length ratio, "
        "and character 3-gram similarity. A logistic regression classifier weighs all seven "
        "features together to produce a similarity estimate. "
        "Results are indicators for contextual human review, not proof of misconduct. "
        "Standard definitions, assignment templates, and common citations can elevate scores "
        "on independent work."
    )