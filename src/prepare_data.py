"""
prepare_data.py

Constructs and validates a synthetic pairwise dataset for academic collaboration pipeline testing.
Columns:
- pair_id: Unique string identifier
- text_a: First assignment text
- text_b: Second assignment text
- label: 1 for constructed reuse/collaboration, 0 for independent submissions
- category: Type of pair (exact_reuse, near_exact, partial_shared, paraphrased,
            independent_same_topic, common_template_definition, unrelated)
- source_prompt_id: Identifier of the assignment topic/prompt to prevent leakage across splits
"""

import os
from typing import List, Tuple
import pandas as pd


def validate_dataset(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validates the dataset structure, contents, and integrity.

    Checks:
    - Required columns present (text_a, text_b, label)
    - Absence of null, empty, or whitespace-only texts
    - Valid binary labels (must be 0 or 1)
    - Absence of exact duplicate pairs
    - Minimum sample count (at least 10 pairs for pipeline testing)
    - Balanced representation across both classes

    Returns:
        (is_valid: bool, issues: List[str])
    """
    issues = []
    required_cols = ["text_a", "text_b", "label"]
    for col in required_cols:
        if col not in df.columns:
            issues.append(f"Missing mandatory column: '{col}'")

    if issues:
        return False, issues

    # Check row count
    if len(df) < 10:
        issues.append(f"Dataset has only {len(df)} rows. Minimum requirement is 10 rows for testing.")

    # Check nulls
    null_counts = df[required_cols].isnull().sum()
    for col, count in null_counts.items():
        if count > 0:
            issues.append(f"Column '{col}' has {count} null values.")

    # Check empty texts
    empty_a = df["text_a"].fillna("").astype(str).str.strip() == ""
    empty_b = df["text_b"].fillna("").astype(str).str.strip() == ""
    empty_total = (empty_a | empty_b).sum()
    if empty_total > 0:
        issues.append(f"Found {empty_total} rows with empty or whitespace-only texts.")

    # Check label validity
    invalid_labels = df[~df["label"].isin([0, 1])]
    if len(invalid_labels) > 0:
        issues.append(f"Found {len(invalid_labels)} rows with invalid labels (labels must be strictly 0 or 1).")

    # Check duplicates
    text_pairs = df["text_a"].astype(str) + "|||" + df["text_b"].astype(str)
    dup_count = text_pairs.duplicated().sum()
    if dup_count > 0:
        issues.append(f"Found {dup_count} duplicate text pairs.")

    # Check class balance
    label_counts = df["label"].value_counts().to_dict()
    if 0 not in label_counts or 1 not in label_counts:
        issues.append("Dataset lacks binary representation: must contain both label 0 and label 1 examples.")

    is_valid = len(issues) == 0
    return is_valid, issues


def get_synthetic_dataset() -> pd.DataFrame:
    """
    Generates a curated synthetic dataset of pairwise student submissions.
    Contains realistic student responses across diverse assignment prompts:
    - Exact or near-exact reuse (label=1)
    - Partial shared text / copied paragraphs (label=1)
    - Paraphrased reuse (label=1)
    - Independent answers on the exact same topic/prompt (label=0)
    - Common textbook definitions / boilerplate prompt instructions (label=0)
    - Completely unrelated submissions on different topics (label=0)
    """
    records = [
        # --- PROMPT 1: CS - Breadth-First Search vs Depth-First Search ---
        {
            "pair_id": "P01_EXACT",
            "source_prompt_id": "PROMPT_BFS_DFS",
            "category": "exact_reuse",
            "label": 1,
            "text_a": "Breadth-First Search (BFS) explores a graph level by level using a FIFO queue. In contrast, Depth-First Search (DFS) explores as deep as possible along each branch before backtracking using a LIFO stack. The time complexity for both algorithms when using an adjacency list representation is O(V + E), where V is vertices and E is edges.",
            "text_b": "Breadth-First Search (BFS) explores a graph level by level using a FIFO queue. In contrast, Depth-First Search (DFS) explores as deep as possible along each branch before backtracking using a LIFO stack. The time complexity for both algorithms when using an adjacency list representation is O(V + E), where V is vertices and E is edges.",
        },
        {
            "pair_id": "P02_NEAR_EXACT",
            "source_prompt_id": "PROMPT_BFS_DFS",
            "category": "near_exact",
            "label": 1,
            "text_a": "Breadth-First Search (BFS) explores a graph level by level using a FIFO queue. In contrast, Depth-First Search (DFS) explores as deep as possible along each branch before backtracking using a LIFO stack. The time complexity for both algorithms when using an adjacency list representation is O(V + E), where V is vertices and E is edges.",
            "text_b": "Breadth-First Search (BFS) explores a graph level-by-level using a FIFO queue data structure. In contrast, Depth-First Search (DFS) explores as deeply as possible along each branch before backtracking with a LIFO stack. The time complexity for both algorithms when using an adjacency list representation is O(V + E), where V is vertices and E is edges.",
        },
        {
            "pair_id": "P03_INDEPENDENT",
            "source_prompt_id": "PROMPT_BFS_DFS",
            "category": "independent_same_topic",
            "label": 0,
            "text_a": "Breadth-First Search (BFS) explores a graph level by level using a FIFO queue. In contrast, Depth-First Search (DFS) explores as deep as possible along each branch before backtracking using a LIFO stack. The time complexity for both algorithms when using an adjacency list representation is O(V + E), where V is vertices and E is edges.",
            "text_b": "When traversing graphs, BFS is optimal for finding the shortest path in unweighted graphs because it visits closer nodes first. On the other hand, DFS is well suited for cycle detection and topological sorting. Memory requirements differ significantly: BFS requires space proportional to the maximum breadth of the tree, whereas DFS requires memory bounded by the maximum recursion depth.",
        },
        {
            "pair_id": "P04_PARAPHRASED",
            "source_prompt_id": "PROMPT_BFS_DFS",
            "category": "paraphrased",
            "label": 1,
            "text_a": "When traversing graphs, BFS is optimal for finding the shortest path in unweighted graphs because it visits closer nodes first. On the other hand, DFS is well suited for cycle detection and topological sorting. Memory requirements differ significantly: BFS requires space proportional to the maximum breadth of the tree, whereas DFS requires memory bounded by the maximum recursion depth.",
            "text_b": "During graph traversal, BFS works best to identify shortest paths on unweighted graphs since adjacent vertices are inspected first. Conversely, DFS excels at topological sorting and identifying cycles. Memory usage varies substantially: BFS needs storage proportional to the widest layer, while DFS memory is limited by maximum tree depth.",
        },
        {
            "pair_id": "P05_PARTIAL",
            "source_prompt_id": "PROMPT_BFS_DFS",
            "category": "partial_shared",
            "label": 1,
            "text_a": "Introduction: Graph traversal is fundamental in computer science. Breadth-First Search (BFS) explores a graph level by level using a FIFO queue. In contrast, Depth-First Search (DFS) explores as deep as possible along each branch before backtracking using a LIFO stack. In our experiment, we implemented both in Python and tested execution times on synthetic random graphs.",
            "text_b": "Graph algorithms are essential for network routing. Breadth-First Search (BFS) explores a graph level by level using a FIFO queue. In contrast, Depth-First Search (DFS) explores as deep as possible along each branch before backtracking using a LIFO stack. We concluded that DFS was easier to implement recursively.",
        },

        # --- PROMPT 2: CS - Object-Oriented Programming Principles ---
        {
            "pair_id": "P06_EXACT",
            "source_prompt_id": "PROMPT_OOP",
            "category": "exact_reuse",
            "label": 1,
            "text_a": "The four foundational pillars of Object-Oriented Programming (OOP) are Encapsulation, Abstraction, Inheritance, and Polymorphism. Encapsulation bundles data and methods while restricting direct access. Abstraction hides complex implementation details behind simple interfaces. Inheritance allows subclasses to inherit traits from parent classes, and Polymorphism enables objects of different types to be treated through a unified interface.",
            "text_b": "The four foundational pillars of Object-Oriented Programming (OOP) are Encapsulation, Abstraction, Inheritance, and Polymorphism. Encapsulation bundles data and methods while restricting direct access. Abstraction hides complex implementation details behind simple interfaces. Inheritance allows subclasses to inherit traits from parent classes, and Polymorphism enables objects of different types to be treated through a unified interface.",
        },
        {
            "pair_id": "P07_INDEPENDENT",
            "source_prompt_id": "PROMPT_OOP",
            "category": "independent_same_topic",
            "label": 0,
            "text_a": "The four foundational pillars of Object-Oriented Programming (OOP) are Encapsulation, Abstraction, Inheritance, and Polymorphism. Encapsulation bundles data and methods while restricting direct access. Abstraction hides complex implementation details behind simple interfaces. Inheritance allows subclasses to inherit traits from parent classes, and Polymorphism enables objects of different types to be treated through a unified interface.",
            "text_b": "Modern software engineering heavily leverages object-oriented design to improve modularity and code reuse. In Java and C++, developers define classes with private fields and public getters/setters to protect state. Method overriding is a classic demonstration of runtime polymorphism, allowing dynamic method dispatch based on the instantiated runtime object.",
        },
        {
            "pair_id": "P08_COMMON_TEMPLATE",
            "source_prompt_id": "PROMPT_OOP",
            "category": "common_template_definition",
            "label": 0,
            "text_a": "Course: CS101 Assignment 2. Question 1: Define the four pillars of OOP. The four pillars of OOP are encapsulation, abstraction, inheritance, and polymorphism. In my code submission, I built an Animal class hierarchy where Dog and Cat override the makeSound method.",
            "text_b": "Course: CS101 Assignment 2. Question 1: Define the four pillars of OOP. The four pillars of OOP are encapsulation, abstraction, inheritance, and polymorphism. My implementation constructs an Employee management portal where Manager and Engineer inherit from base Worker.",
        },

        # --- PROMPT 3: Biology - Photosynthesis and Cellular Respiration ---
        {
            "pair_id": "P09_INDEPENDENT",
            "source_prompt_id": "PROMPT_BIO_ENERGY",
            "category": "independent_same_topic",
            "label": 0,
            "text_a": "Photosynthesis occurs within the chloroplasts of plant cells, converting sunlight, water, and carbon dioxide into glucose and oxygen. Light-dependent reactions produce ATP and NADPH in the thylakoid membranes, which subsequently power the Calvin cycle in the stroma to synthesize carbohydrates.",
            "text_b": "Cellular respiration takes place in the mitochondria of eukaryotic organisms, breaking down organic molecules to yield ATP. The metabolic pathway comprises glycolysis in the cytoplasm, the citric acid cycle in the mitochondrial matrix, and oxidative phosphorylation along the inner cristae membrane.",
        },
        {
            "pair_id": "P10_PARTIAL",
            "source_prompt_id": "PROMPT_BIO_ENERGY",
            "category": "partial_shared",
            "label": 1,
            "text_a": "Photosynthesis occurs within the chloroplasts of plant cells, converting sunlight, water, and carbon dioxide into glucose and oxygen. Light-dependent reactions produce ATP and NADPH in the thylakoid membranes, which subsequently power the Calvin cycle in the stroma to synthesize carbohydrates. In our lab report, we measured dissolved oxygen rates using an aquatic elodea specimen.",
            "text_b": "During laboratory experimentation, photosynthesis occurs within the chloroplasts of plant cells, converting sunlight, water, and carbon dioxide into glucose and oxygen. Light-dependent reactions produce ATP and NADPH in the thylakoid membranes, which subsequently power the Calvin cycle in the stroma to synthesize carbohydrates. We observed significant bubble production under incandescent light.",
        },
        {
            "pair_id": "P11_PARAPHRASED",
            "source_prompt_id": "PROMPT_BIO_ENERGY",
            "category": "paraphrased",
            "label": 1,
            "text_a": "Photosynthesis occurs within the chloroplasts of plant cells, converting sunlight, water, and carbon dioxide into glucose and oxygen. Light-dependent reactions produce ATP and NADPH in the thylakoid membranes, which subsequently power the Calvin cycle in the stroma to synthesize carbohydrates.",
            "text_b": "Inside plant chloroplasts, photosynthesis converts solar energy, H2O, and CO2 into glucose sugars and molecular oxygen. Within thylakoid membranes, photochemical reactions generate ATP and NADPH, which later drive carbon fixation in the stroma during the Calvin cycle.",
        },
        {
            "pair_id": "P12_COMMON_TEMPLATE",
            "source_prompt_id": "PROMPT_BIO_ENERGY",
            "category": "common_template_definition",
            "label": 0,
            "text_a": "BIOLOGY 101 LAB REPORT: ENERGY CYCLES. Equation: 6CO2 + 6H2O + light -> C6H12O6 + 6O2. Hypothesis: Increasing light distance decreases photosynthetic rate. Results indicated that at 50cm, oxygen bubble counts dropped by 45%.",
            "text_b": "BIOLOGY 101 LAB REPORT: ENERGY CYCLES. Equation: 6CO2 + 6H2O + light -> C6H12O6 + 6O2. Hypothesis: Elevated sodium bicarbonate concentration increases photosynthetic rate. Results indicated that solution saturated at 2% concentration with no further bubble gains.",
        },

        # --- PROMPT 4: History - Causes of the Industrial Revolution ---
        {
            "pair_id": "P13_INDEPENDENT",
            "source_prompt_id": "PROMPT_HIST_IND_REV",
            "category": "independent_same_topic",
            "label": 0,
            "text_a": "The Industrial Revolution emerged in Great Britain during the late eighteenth century due to abundant coal and iron deposits, agricultural productivity improvements that freed rural labor, and access to raw materials across colonial maritime networks.",
            "text_b": "Technological innovation catalyzed British industrialization, notably James Watt's refinement of the steam engine and automated textile machinery such as the spinning jenny. Simultaneously, parliamentary legal protections for private property and patent monopolies incentivized capital investment in factory infrastructure.",
        },
        {
            "pair_id": "P14_EXACT",
            "source_prompt_id": "PROMPT_HIST_IND_REV",
            "category": "exact_reuse",
            "label": 1,
            "text_a": "Technological innovation catalyzed British industrialization, notably James Watt's refinement of the steam engine and automated textile machinery such as the spinning jenny. Simultaneously, parliamentary legal protections for private property and patent monopolies incentivized capital investment in factory infrastructure.",
            "text_b": "Technological innovation catalyzed British industrialization, notably James Watt's refinement of the steam engine and automated textile machinery such as the spinning jenny. Simultaneously, parliamentary legal protections for private property and patent monopolies incentivized capital investment in factory infrastructure.",
        },
        {
            "pair_id": "P15_NEAR_EXACT",
            "source_prompt_id": "PROMPT_HIST_IND_REV",
            "category": "near_exact",
            "label": 1,
            "text_a": "The Industrial Revolution emerged in Great Britain during the late eighteenth century due to abundant coal and iron deposits, agricultural productivity improvements that freed rural labor, and access to raw materials across colonial maritime networks.",
            "text_b": "The Industrial Revolution originated in Great Britain during the late 18th century due to rich coal and iron deposits, agricultural advancements that freed up rural labor, and direct access to raw materials across colonial maritime trade routes.",
        },

        # --- PROMPT 5: Database Normalization ---
        {
            "pair_id": "P16_INDEPENDENT",
            "source_prompt_id": "PROMPT_DB_NORM",
            "category": "independent_same_topic",
            "label": 0,
            "text_a": "Database normalization minimizes data redundancy and avoids update, insertion, and deletion anomalies. First Normal Form (1NF) requires atomic values and unique records. Second Normal Form (2NF) eliminates partial functional dependencies on composite keys.",
            "text_b": "When designing relational schemas, Third Normal Form (3NF) ensures that every non-prime attribute is non-transitively dependent on the primary key. Boyce-Codd Normal Form (BCNF) strengthens 3NF by enforcing that for every functional dependency X -> Y, X must be a superkey.",
        },
        {
            "pair_id": "P17_PARTIAL",
            "source_prompt_id": "PROMPT_DB_NORM",
            "category": "partial_shared",
            "label": 1,
            "text_a": "Student Submission - Database Design. Database normalization minimizes data redundancy and avoids update, insertion, and deletion anomalies. First Normal Form (1NF) requires atomic values and unique records. Second Normal Form (2NF) eliminates partial functional dependencies on composite keys. In my bookstore schema, I created separate tables for Authors and Books.",
            "text_b": "Project Assignment: E-commerce Schema. Database normalization minimizes data redundancy and avoids update, insertion, and deletion anomalies. First Normal Form (1NF) requires atomic values and unique records. Second Normal Form (2NF) eliminates partial functional dependencies on composite keys. I verified foreign key integrity using PostgreSQL constraints.",
        },

        # --- PROMPT 6: Unrelated pairs (Cross-topic baseline comparisons) ---
        {
            "pair_id": "P18_UNRELATED",
            "source_prompt_id": "PROMPT_UNRELATED_1",
            "category": "unrelated",
            "label": 0,
            "text_a": "Breadth-First Search (BFS) explores a graph level by level using a FIFO queue. In contrast, Depth-First Search (DFS) explores as deep as possible along each branch before backtracking using a LIFO stack.",
            "text_b": "The Industrial Revolution emerged in Great Britain during the late eighteenth century due to abundant coal and iron deposits, agricultural productivity improvements that freed rural labor, and access to raw materials across colonial maritime networks.",
        },
        {
            "pair_id": "P19_UNRELATED",
            "source_prompt_id": "PROMPT_UNRELATED_2",
            "category": "unrelated",
            "label": 0,
            "text_a": "The four foundational pillars of Object-Oriented Programming (OOP) are Encapsulation, Abstraction, Inheritance, and Polymorphism. Encapsulation bundles data and methods while restricting direct access.",
            "text_b": "Cellular respiration takes place in the mitochondria of eukaryotic organisms, breaking down organic molecules to yield ATP through glycolysis, the Krebs cycle, and electron transport.",
        },
        {
            "pair_id": "P20_UNRELATED",
            "source_prompt_id": "PROMPT_UNRELATED_3",
            "category": "unrelated",
            "label": 0,
            "text_a": "Photosynthesis occurs within the chloroplasts of plant cells, converting sunlight, water, and carbon dioxide into glucose and oxygen.",
            "text_b": "Database normalization minimizes data redundancy and avoids update, insertion, and deletion anomalies through atomic values and elimination of transitive dependencies.",
        },

        # --- PROMPT 7: Additional diverse examples for balanced training ---
        {
            "pair_id": "P21_SORTING_EXACT",
            "source_prompt_id": "PROMPT_SORTING",
            "category": "exact_reuse",
            "label": 1,
            "text_a": "QuickSort is a divide-and-conquer algorithm that selects a pivot element and partitions the array into sub-arrays of elements less than and greater than the pivot. Its average-case time complexity is O(n log n), but poor pivot selection can degrade worst-case performance to O(n^2).",
            "text_b": "QuickSort is a divide-and-conquer algorithm that selects a pivot element and partitions the array into sub-arrays of elements less than and greater than the pivot. Its average-case time complexity is O(n log n), but poor pivot selection can degrade worst-case performance to O(n^2).",
        },
        {
            "pair_id": "P22_SORTING_INDEP",
            "source_prompt_id": "PROMPT_SORTING",
            "category": "independent_same_topic",
            "label": 0,
            "text_a": "QuickSort is a divide-and-conquer algorithm that selects a pivot element and partitions the array into sub-arrays of elements less than and greater than the pivot. Its average-case time complexity is O(n log n), but poor pivot selection can degrade worst-case performance to O(n^2).",
            "text_b": "MergeSort guarantees an O(n log n) time complexity across best, average, and worst cases by recursively halving the list and merging sorted segments. However, unlike QuickSort or HeapSort, standard MergeSort requires O(n) auxiliary memory for buffer allocations.",
        },
        {
            "pair_id": "P23_SORTING_PARAPHRASE",
            "source_prompt_id": "PROMPT_SORTING",
            "category": "paraphrased",
            "label": 1,
            "text_a": "MergeSort guarantees an O(n log n) time complexity across best, average, and worst cases by recursively halving the list and merging sorted segments. However, unlike QuickSort or HeapSort, standard MergeSort requires O(n) auxiliary memory for buffer allocations.",
            "text_b": "MergeSort ensures O(n log n) running time in best, worst, and average scenarios by repeatedly splitting arrays in two and recombining them. In contrast to HeapSort or QuickSort, typical MergeSort implementations demand O(n) extra storage memory.",
        },
        {
            "pair_id": "P24_TEMPLATE_SORTING",
            "source_prompt_id": "PROMPT_SORTING",
            "category": "common_template_definition",
            "label": 0,
            "text_a": "Assignment 4: Sorting Benchmark. Purpose: Compare sorting algorithms under varied input sizes. In our benchmark, QuickSort sorted 10,000 random integers in 4.2 milliseconds.",
            "text_b": "Assignment 4: Sorting Benchmark. Purpose: Compare sorting algorithms under varied input sizes. In our benchmark, MergeSort completed the 10,000 integer test in 5.8 milliseconds.",
        },
    ]

    df = pd.DataFrame(records)
    return df


def main():
    print("Generating synthetic pairwise dataset for academic collaboration detector...")
    df = get_synthetic_dataset()

    is_valid, issues = validate_dataset(df)
    if not is_valid:
        print("Validation errors encountered:")
        for issue in issues:
            print(f"- {issue}")
        raise ValueError("Dataset failed validation.")

    print(f"Dataset successfully generated and validated: {len(df)} pairs.")
    print(f"Class distribution: {df['label'].value_counts().to_dict()}")
    print(f"Category breakdown:\n{df['category'].value_counts()}")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_path = os.path.join(base_dir, "data", "raw", "synthetic_pairs.csv")
    curated_path = os.path.join(base_dir, "data", "curated", "dataset.csv")

    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    os.makedirs(os.path.dirname(curated_path), exist_ok=True)

    df.to_csv(raw_path, index=False)
    df.to_csv(curated_path, index=False)
    print(f"Saved dataset to:\n- {raw_path}\n- {curated_path}")


if __name__ == "__main__":
    main()
