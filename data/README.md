# Data Directory

This directory contains the dataset partitions used for pipeline validation and baseline model development.

## Structure

- `raw/`: Unprocessed synthetic pairwise submissions (`synthetic_pairs.csv`).
- `curated/`: Cleaned, validated dataset (`dataset.csv`) verified via schema checks in `src/prepare_data.py`.
- `processed/`: Intermediate feature matrices or processed splits.

## Schema Details

Each row in `dataset.csv` contains:
- `pair_id`: Unique identifier for the pair (e.g., `P01_EXACT`, `P08_COMMON_TEMPLATE`).
- `source_prompt_id`: Identifier for the prompt/topic (e.g., `PROMPT_BFS_DFS`, `PROMPT_OOP`). Used by `GroupShuffleSplit` to prevent prompt leakage across training and test splits.
- `category`: Subtype label (`exact_reuse`, `near_exact`, `partial_shared`, `paraphrased`, `independent_same_topic`, `common_template_definition`, `unrelated`).
- `label`: `1` for constructed reuse / collaboration, `0` for independent work.
- `text_a`: Text of the first assignment.
- `text_b`: Text of the second assignment.

## Privacy & Ethics
No real student data or personally identifiable information (PII) is stored in this repository. All pairs were constructed synthetically for demonstration and pipeline testing purposes.
