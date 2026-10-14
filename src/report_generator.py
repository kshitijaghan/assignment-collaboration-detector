"""
report_generator.py

Generates structured downloadable reports from comparison results in:
- JSON format (complete structured data)
- CSV format (tabular summary and shared phrases)
- Markdown format (human-readable executive summary)
- HTML format (self-contained report with full assignment text and highlighted matches)
"""

import csv
import html
import io
import json
import re
from typing import Any, Dict


# Regex to strip the HTML highlight span for plain-text formats (CSV, Markdown).
_HIGHLIGHT_HTML_RE = re.compile(r"<span[^>]*>|</span>")


def _strip_highlight_html(text: str) -> str:
    """Removes the HTML highlight span tags, keeping the inner text."""
    return _HIGHLIGHT_HTML_RE.sub("", text)


def _escape_and_highlight(text: str) -> str:
    """
    Escapes HTML special characters in the text while preserving
    the highlight <span> tags already present in the snippet.
    """
    # Split on the highlight span so we can escape everything except the tags.
    parts = re.split(r"(<span[^>]*>|</span>)", text)
    out = []
    for part in parts:
        if part.startswith("<span") or part == "</span>":
            out.append(part)
        else:
            out.append(html.escape(part))
    return "".join(out)


def generate_json_report(result: Dict[str, Any], indent: int = 2) -> str:
    """Serializes full comparison results into formatted JSON."""
    report = {
        "report_title": "Assignment Collaboration Detector - Comparative Evidence Report",
        "comparison_metadata": {
            "timestamp": result["timestamp"],
            "assignment_a_filename": result["filename_a"],
            "assignment_b_filename": result["filename_b"],
            "assignment_a_word_count": result["stats_a"]["word_count"],
            "assignment_b_word_count": result["stats_b"]["word_count"],
        },
        "plain_explanation": result.get("plain_explanation", ""),
        "lexical_similarity_metrics": result["lexical_similarity"],
        "semantic_similarity": result["semantic_similarity"],
        "model_assessment": result["model_assessment"],
        "matching_shared_phrases": result["shared_phrases"],
        "methodology_and_limitations": {
            "methodology": (
                "Calculated TF-IDF cosine similarity using sublinear TF unigrams and bigrams. "
                "Token overlap computed via Jaccard similarity and overlap coefficient. "
                "Shared phrases extracted as non-overlapping contiguous token sequences."
            ),
            "model_limitations": (
                "The classifier is an experimental baseline trained on 24 synthetic pairs. "
                "Its output indicates pattern alignment for screening, not proof of wrongdoing."
            ),
            "human_review_notice": result["disclaimer"],
        },
    }
    return json.dumps(report, indent=indent)


def generate_csv_report(result: Dict[str, Any]) -> str:
    """Generates a structured multi-section CSV report."""
    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(["--- ASSIGNMENT COLLABORATION REPORT SUMMARY ---"])
    writer.writerow(["Comparison Timestamp", result["timestamp"]])
    writer.writerow(["Assignment A Filename", result["filename_a"]])
    writer.writerow(["Assignment B Filename", result["filename_b"]])
    writer.writerow(["Assignment A Word Count", result["stats_a"]["word_count"]])
    writer.writerow(["Assignment B Word Count", result["stats_b"]["word_count"]])
    writer.writerow([])

    writer.writerow(["--- PLAIN-ENGLISH WHY THIS RESULT SUMMARY ---"])
    writer.writerow([result.get("plain_explanation", "").replace("**", "")])
    writer.writerow([])

    writer.writerow(["--- CALCULATED SIMILARITY SCORES ---"])
    writer.writerow(["Metric", "Score / Percentage", "Description"])
    lex = result["lexical_similarity"]
    writer.writerow(["TF-IDF Cosine Similarity", f"{lex['tfidf_cosine_pct']}%", "How much the exact wording overlaps"])
    writer.writerow(["Jaccard Token Overlap", f"{lex['jaccard_token_overlap_pct']}%", "Shared vocabulary proportion"])
    writer.writerow(["Overlap Coefficient", f"{lex['overlap_coefficient_pct']}%", "Containment proportion"])
    writer.writerow(["Shared Unique Words", lex["shared_unique_tokens"], "Count of unique shared vocabulary words"])

    sem = result["semantic_similarity"]
    sem_score_str = f"{sem['score'] * 100:.2f}%" if sem.get("is_available") and sem.get("score") is not None else "Not enabled"
    writer.writerow(["Semantic Embedding Score", sem_score_str, sem.get("message", "How similar the meaning appears to be.")])
    writer.writerow([])

    writer.writerow(["--- MODEL ASSESSMENT (EXPERIMENTAL ESTIMATE) ---"])
    ma = result["model_assessment"]
    writer.writerow(["Classifier Loaded", "Yes" if ma.get("is_available") else "No"])
    writer.writerow(["Assessment Finding", ma.get("assessment_label", "N/A")])
    if ma.get("probability") is not None:
        writer.writerow(["Model Probability Score", f"{ma.get('probability') * 100:.2f}%"])
    writer.writerow(["Model Note", ma.get("confidence_note", "")])
    writer.writerow([])

    writer.writerow(["--- MATCHING SHARED PHRASES (MIN LENGTH: " + str(result.get("min_phrase_words_config", 4)) + " WORDS) ---"])
    writer.writerow(["Index", "Word Count", "Shared Phrase Text"])
    for idx, p in enumerate(result.get("shared_phrases", []), 1):
        writer.writerow([idx, p["word_count"], p["phrase"]])
    writer.writerow([])

    writer.writerow(["--- RESPONSIBLE INTERPRETATION NOTICE ---"])
    writer.writerow([result["disclaimer"]])

    return output.getvalue()


def generate_markdown_report(result: Dict[str, Any]) -> str:
    """Generates an executive evidence markdown document."""
    lex = result["lexical_similarity"]
    ma = result["model_assessment"]
    sem = result["semantic_similarity"]

    sem_val = f"{sem['score'] * 100:.1f}%" if sem.get("is_available") and sem.get("score") is not None else "Not enabled"

    md = f"""# Assignment Collaboration Evidence Report

**Generated on:** {result['timestamp']}  
**Assignment A:** `{result['filename_a']}` ({result['stats_a']['word_count']} words)  
**Assignment B:** `{result['filename_b']}` ({result['stats_b']['word_count']} words)  

---

## 1. Summary & Plain-English Explanation

{result.get('plain_explanation', '')}

---

## 2. Quantitative Similarity Metrics

| Indicator | Calculated Value | Explanation |
| :--- | :--- | :--- |
| **TF-IDF Lexical Similarity** | **{lex['tfidf_cosine_pct']}%** | How much the exact wording overlaps. |
| **Token Overlap (Jaccard)** | **{lex['jaccard_token_overlap_pct']}%** | Proportion of shared vocabulary. |
| **Containment (Overlap Coef.)** | **{lex['overlap_coefficient_pct']}%** | Proportion of smaller document found in larger. |
| **Shared Unique Words** | **{lex['shared_unique_tokens']}** | Count of unique shared words. |
| **Semantic Similarity** | **{sem_val}** | How similar the meaning appears to be. |

---

## 3. Experimental Model Assessment
- **Status:** {'Active' if ma.get('is_available') else 'Not Loaded'}
- **Assessment Finding:** {ma.get('assessment_label', 'N/A')}
- **Model Confidence Score:** {f"{ma.get('probability') * 100:.1f}%" if ma.get('probability') is not None else 'N/A'}
- **Note:** {ma.get('confidence_note', '')}

---

## 4. Shared Matching Passages ({result['shared_phrase_count']} Detected)
Configured minimum length: **{result.get('min_phrase_words_config', 4)} words**

"""
    if result["shared_phrases"]:
        for idx, p in enumerate(result["shared_phrases"], 1):
            snippet_a = _strip_highlight_html(p.get("snippet_a", p["phrase"]))
            snippet_b = _strip_highlight_html(p.get("snippet_b", p["phrase"]))
            md += f"### Match #{idx} — {p['word_count']} matching words\n"
            md += f"- **Matched Text:** \"{p['phrase']}\"\n"
            md += f"- **In Assignment A:** {snippet_a}\n"
            md += f"- **In Assignment B:** {snippet_b}\n\n"
    else:
        md += "*No matching continuous phrases exceeding the configured threshold were detected.*\n\n"

    md += f"""---

## 5. Model Limitations & Human Review Imperative
> [!IMPORTANT]
> **Human Review Required:** {result['disclaimer']}

- The classifier is an experimental baseline trained on 22 synthetic pairs.
- Predictions indicate statistical similarity patterns, not proof of misconduct.
"""
    return md


def generate_html_report(result: Dict[str, Any]) -> str:
    """
    Generates a self-contained HTML report containing:
    - Header with metadata
    - Summary band
    - Similarity metrics table
    - Model feature table
    - Full text of both assignments side by side, with matched phrases highlighted
    - Download-notice footer

    This is the most complete report format — suitable for opening in any browser.
    """
    lex = result["lexical_similarity"]
    ma = result["model_assessment"]
    sem = result["semantic_similarity"]

    lex_pct = lex["tfidf_cosine_pct"]

    # Determine band color
    if lex_pct >= 75:
        band_color = "#fef2f2"
        band_border = "#dc2626"
        band_text = "#7f1d1d"
        band_label = "High overlap detected"
    elif lex_pct >= 35:
        band_color = "#fffbeb"
        band_border = "#f59e0b"
        band_text = "#78350f"
        band_label = "Partial overlap"
    else:
        band_color = "#ecfdf5"
        band_border = "#10b981"
        band_text = "#064e3b"
        band_label = "Low overlap"

    # Build match spans for highlighting inside the full text.
    # We tokenize on whitespace to align with the matched phrase tokens.
    def build_highlighted_full_text(full_text: str, matches: list) -> str:
        """
        Returns HTML with each matched phrase wrapped in a <mark> element,
        applied globally (not just first occurrence).
        """
        escaped = html.escape(full_text)
        # Sort matches by phrase length (longest first) to avoid partial re-highlighting.
        sorted_matches = sorted(matches, key=lambda m: m["word_count"], reverse=True)
        for m in sorted_matches:
            phrase = m["phrase"]
            escaped_phrase = html.escape(phrase)
            # Replace case-insensitively, once per occurrence, wrapping in <mark>.
            pattern = re.compile(re.escape(escaped_phrase), re.IGNORECASE)
            replacement = (
                '<mark style="background-color:#fde68a; padding:1px 3px; '
                'border-radius:3px; font-weight:600;">\\g<0></mark>'
            )
            escaped = pattern.sub(replacement, escaped)
        # Preserve line breaks.
        return escaped.replace("\n", "<br>")

    full_text_a_html = build_highlighted_full_text(
        result.get("_full_text_a", ""), result.get("shared_phrases", [])
    )
    full_text_b_html = build_highlighted_full_text(
        result.get("_full_text_b", ""), result.get("shared_phrases", [])
    )

    semantic_row = ""
    if sem.get("is_available") and sem.get("score") is not None:
        semantic_row = (
            f"<tr><td>Semantic similarity</td>"
            f"<td><strong>{sem['score'] * 100:.1f}%</strong></td>"
            f"<td>How similar the meaning appears to be.</td></tr>"
        )

    model_row = ""
    if ma.get("is_available") and ma.get("probability") is not None:
        model_row = (
            f"<tr><td>Classifier estimate</td>"
            f"<td><strong>{ma['probability'] * 100:.1f}%</strong> "
            f"({ma.get('assessment_label', '')})</td>"
            f"<td>Experimental — uses all 7 features together.</td></tr>"
        )

    # Feature table rows
    feature_rows_html = ""
    fv = ma.get("feature_vector") or {}
    feature_rows = [
        ("Wording overlap (TF-IDF cosine)", f"{lex['tfidf_cosine_pct']:.1f} %",
         "Weighted overlap of word and 2-word phrases."),
        ("Shared vocabulary (Jaccard)", f"{lex['jaccard_token_overlap_pct']:.1f} %",
         "Proportion of shared unique words across both documents."),
        ("Containment (overlap coefficient)", f"{lex['overlap_coefficient_pct']:.1f} %",
         "How much of the shorter document appears inside the longer one."),
        ("Longest shared passage", f"{result.get('longest_shared_phrase_words', 0)} words",
         "Length of the longest continuous matching phrase."),
        ("Number of shared passages", str(result.get("shared_phrase_count", 0)),
         "How many distinct matching blocks were found."),
        ("Document length ratio", f"{result.get('doc_length_ratio', 1.0):.2f}",
         "Ratio of shorter to longer document. 1.0 = equal length."),
        ("Character 3-gram similarity",
         f"{fv.get('char_3gram_similarity', 0) * 100:.1f} %" if fv else "N/A",
         "Sub-word overlap. Catches minor spelling/wording changes."),
    ]
    for feat, val, meaning in feature_rows:
        feature_rows_html += f"<tr><td>{html.escape(feat)}</td><td><strong>{html.escape(val)}</strong></td><td>{html.escape(meaning)}</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Assignment Collaboration Report — {html.escape(result['filename_a'])} vs {html.escape(result['filename_b'])}</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background-color: #f8fafc;
    color: #0f172a;
    margin: 0;
    padding: 2rem;
    line-height: 1.55;
  }}
  .container {{
    max-width: 1100px;
    margin: 0 auto;
    background-color: #ffffff;
    border-radius: 12px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.08);
    padding: 2rem 2.2rem 2.4rem 2.2rem;
  }}
  h1 {{
    color: #3730a3;
    margin-top: 0;
    margin-bottom: 0.2rem;
    font-size: 1.6rem;
  }}
  .meta {{
    color: #64748b;
    font-size: 0.92rem;
    margin-bottom: 1.5rem;
  }}
  h2 {{
    color: #0f172a;
    font-size: 1.15rem;
    margin-top: 1.9rem;
    margin-bottom: 0.7rem;
    padding-bottom: 0.35rem;
    border-bottom: 2px solid #e2e8f0;
  }}
  .summary-band {{
    padding: 1rem 1.2rem;
    border-radius: 8px;
    background-color: {band_color};
    border-left: 5px solid {band_border};
    color: {band_text};
    margin-bottom: 1.3rem;
    font-size: 1rem;
  }}
  .summary-band strong {{ font-weight: 700; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin-top: 0.5rem;
  }}
  th, td {{
    text-align: left;
    padding: 0.6rem 0.8rem;
    border-bottom: 1px solid #e2e8f0;
    vertical-align: top;
    font-size: 0.92rem;
  }}
  th {{
    background-color: #f1f5f9;
    font-weight: 600;
    color: #334155;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }}
  .explanation {{
    background-color: #eef2ff;
    border-left: 4px solid #3730a3;
    padding: 0.9rem 1.1rem;
    border-radius: 6px;
    color: #1e1b4b;
    font-size: 0.98rem;
  }}
  .match-card {{
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.7rem;
    background-color: #fbfcfe;
  }}
  .match-label {{
    font-size: 0.78rem;
    font-weight: 700;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.35rem;
  }}
  .assignment-block {{
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    background-color: #fbfcfe;
    font-size: 0.93rem;
    line-height: 1.7;
    color: #1e293b;
    max-height: none;
  }}
  .assignment-title {{
    font-weight: 700;
    color: #3730a3;
    margin-bottom: 0.5rem;
    font-size: 0.95rem;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1rem;
    margin-top: 0.5rem;
  }}
  @media (max-width: 760px) {{
    .two-col {{ grid-template-columns: 1fr; }}
  }}
  .footer {{
    margin-top: 2rem;
    padding-top: 1rem;
    border-top: 1px solid #e2e8f0;
    color: #64748b;
    font-size: 0.83rem;
  }}
  mark {{
    background-color: #fde68a;
    padding: 1px 3px;
    border-radius: 3px;
    font-weight: 600;
    color: #78350f;
  }}
</style>
</head>
<body>
  <div class="container">
    <h1>Assignment Collaboration Evidence Report</h1>
    <div class="meta">
      Generated on {html.escape(result['timestamp'])}<br>
      <strong>Assignment A:</strong> {html.escape(result['filename_a'])} ({result['stats_a']['word_count']} words) &nbsp;|&nbsp;
      <strong>Assignment B:</strong> {html.escape(result['filename_b'])} ({result['stats_b']['word_count']} words)
    </div>

    <div class="summary-band">
      <strong>{band_label}.</strong> {html.escape(result.get('plain_explanation', '')[:400])}
    </div>

    <h2>1. Why this result</h2>
    <div class="explanation">{html.escape(result.get('plain_explanation', ''))}</div>

    <h2>2. Similarity metrics</h2>
    <table>
      <thead>
        <tr><th>Metric</th><th>Value</th><th>What it means</th></tr>
      </thead>
      <tbody>
        <tr>
          <td>Wording overlap (TF-IDF cosine)</td>
          <td><strong>{lex['tfidf_cosine_pct']:.1f}%</strong></td>
          <td>How much the exact wording overlaps.</td>
        </tr>
        <tr>
          <td>Shared vocabulary (Jaccard)</td>
          <td><strong>{lex['jaccard_token_overlap_pct']:.1f}%</strong></td>
          <td>Proportion of shared unique words.</td>
        </tr>
        <tr>
          <td>Containment (overlap coefficient)</td>
          <td><strong>{lex['overlap_coefficient_pct']:.1f}%</strong></td>
          <td>How much of the shorter doc appears in the longer one.</td>
        </tr>
        {semantic_row}
        {model_row}
      </tbody>
    </table>

    <h2>3. What the classifier looked at</h2>
    <table>
      <thead>
        <tr><th>Feature</th><th>Value</th><th>What it means</th></tr>
      </thead>
      <tbody>
        {feature_rows_html}
      </tbody>
    </table>

    <h2>4. Full assignment text with matched phrases highlighted</h2>
    <p style="color:#64748b; font-size:0.9rem;">
      Matched passages are highlighted in <mark>yellow</mark>.
      These are the exact spans of text that contributed to the similarity score.
    </p>
    <div class="two-col">
      <div class="assignment-block">
        <div class="assignment-title">Assignment A — {html.escape(result['filename_a'])}</div>
        {full_text_a_html}
      </div>
      <div class="assignment-block">
        <div class="assignment-title">Assignment B — {html.escape(result['filename_b'])}</div>
        {full_text_b_html}
      </div>
    </div>

    <h2>5. Matched phrases summary</h2>
    {"".join(f'''
      <div class="match-card">
        <div class="match-label">Match #{idx} — {p["word_count"]} words</div>
        <div>{_escape_and_highlight(p.get("snippet_a", p["phrase"]))}</div>
        <div style="margin-top:0.4rem;">{_escape_and_highlight(p.get("snippet_b", p["phrase"]))}</div>
      </div>
    ''' for idx, p in enumerate(result.get("shared_phrases", [])[:10], start=1)) or "<p><em>No matching continuous phrases above the configured threshold.</em></p>"}

    <h2>6. Responsible interpretation</h2>
    <p style="font-size:0.92rem; color:#475569;">
      {html.escape(result['disclaimer'])}
    </p>

    <div class="footer">
      Assignment Collaboration Detector — report generated automatically.
      Results are indicators for human review, not proof of misconduct.
    </div>
  </div>
</body>
</html>
"""