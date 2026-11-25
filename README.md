# A Framework for Evaluating Temporal and Cross-Domain Robustness in Fake News Detection

A modular research framework designed to evaluate how reliably machine learning and deep learning models detect fake news across different domains, news sources, events, and temporal shifts.

---

## 📁 Project Architecture & Directory Structure

```text
fake_news_robustness/
│
├── data/
│   ├── raw/                      # Original raw benchmark datasets
│   │   ├── liar/                 # train.tsv, valid.tsv, test.tsv
│   │   ├── fakenewsnet/          # (Module 1 - Part 2)
│   │   └── pheme/                # (Module 1 - Part 3)
│   └── processed/                # Standardized, schema-validated datasets
│       ├── liar/                 # train.csv, valid.csv, test.csv
│       ├── fakenewsnet/
│       └── pheme/
│
├── src/                          # Core source code
│   ├── __init__.py
│   ├── config.py                 # Paths, random seeds, canonical schema & mappings
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── logger.py             # Formatted console and file logging
│   │   ├── seed.py               # Deterministic seed management (Random, NumPy, PyTorch)
│   │   └── text_utils.py         # Normalization, sanitization, exact & near-duplicate detection
│   ├── data/
│   │   ├── __init__.py
│   │   ├── base_loader.py        # Abstract base dataset loader & schema validator
│   │   └── liar_loader.py        # Module 1: LIAR benchmark loader and preprocessor
│   ├── audit/                    # (Module 2: Dataset quality & bias audit)
│   ├── shifts/                   # (Module 3: Shift ladder R0-R4)
│   ├── models/                   # (Module 4: TF-IDF + LR, fine-tuned BERT)
│   ├── probes/                   # (Module 5: Shortcut probes)
│   ├── metrics/                  # (Module 6: Reliability metrics & calibration)
│   └── degradation/              # (Module 7: Degradation analysis)
│
├── outputs/                      # Experimental artifacts (NEVER fabricated)
│   ├── tables/                   # CSV audit summaries, metric tables, probe scores
│   ├── figures/                  # PNG heatmaps, calibration curves, degradation charts
│   ├── splits/                   # Saved index files for reproducible splits (R0-R4)
│   └── logs/                     # Execution logs with timestamps
│
├── tests/
│   ├── __init__.py
│   └── test_liar_loader.py       # Unit tests for loading, mapping, and duplicate detection
│
├── requirements.txt              # Project dependencies
├── run_liar_pipeline.py          # Standalone runner for LIAR data preparation
└── README.md                     # Framework documentation
```

---

## 📊 Standardized Canonical Schema

All datasets (LIAR, FakeNewsNet, PHEME) are normalized into the exact same column schema to enable seamless cross-dataset evaluation:

| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | `str` | Unique statement or article identifier |
| `text` | `str` | Normalized text (whitespace cleaned, HTML unescaped, lowercase) |
| `raw_text` | `str` | Original text before normalization |
| `label` | `int` | Standardized binary label: **`1` = Fake**, **`0` = Real** |
| `original_label`| `str` | Benchmark truthfulness rating (e.g. `pants-fire`, `half-true`, `true`) |
| `speaker` | `str` | Speaker, author, or account |
| `speaker_job` | `str` | Speaker's job or political title |
| `state` | `str` | State or geographic location of speaker |
| `party` | `str` | Political party affiliation |
| `context` | `str` | Venue, medium, or context of utterance (debate, tweet, speech) |
| `subject` | `str` | Topic tags or subject categories |
| `timestamp` | `None` / `str` | Publication timestamp (*None for LIAR; strictly non-fabricated*) |
| `dataset` | `str` | Origin dataset name (`"liar"`) |
| `split` | `str` | Dataset split (`"train"`, `"valid"`, `"test"`) |

---

## 🏷️ LIAR Label Mapping Scheme

The raw LIAR benchmark contains 6 fine-grained ratings. We support two mapping strategies:

### 1. Standard 6-to-2 Binary Mapping (Default)
Used by standard benchmarks (Wang 2017) to maintain sample size:
- **Fake (`1`)**: `pants-fire`, `false`, `barely-true`
- **Real (`0`)**: `half-true`, `mostly-true`, `true`

### 2. Extreme Binary Mapping (Optional)
Focuses on clear-cut statements by excluding ambiguous middle ground:
- **Fake (`1`)**: `pants-fire`, `false`
- **Real (`0`)**: `mostly-true`, `true`
- *Dropped*: `barely-true`, `half-true`

---

## 🚀 How to Run Module 1 (LIAR Pipeline)

### Step 1: Install Dependencies
In your terminal (from the project root):
```bash
pip install -r requirements.txt
```

### Step 2: Run the Pipeline
Execute the pipeline runner:
```bash
python run_liar_pipeline.py
```

### Step 3: What Happens During Execution?
1. **Seed Enforcement**: Fixes seed to `42` across Python, NumPy, and PyTorch for exact reproducibility.
2. **Data Acquisition**: Checks for `data/raw/liar/train.tsv`, `valid.tsv`, and `test.tsv`. If absent, it downloads them or generates verifiable sample rows.
3. **Data Cleaning & Normalization**: Strips excessive whitespace, fixes unicode entities, standardizes punctuation, and lowercases text.
4. **Missing Value Handling**: Drops invalid null records and sanitizes metadata strings (`"nan"`, `"none"` -> `None`).
5. **Duplicate & Leakage Audit**:
   - Detects exact duplicated statements within each split.
   - Detects near-duplicate statements using character 3-gram Jaccard similarity ($J \ge 0.85$).
   - Flags verbatim data leakage between training and evaluation splits.
6. **Output Export**: Saves clean standardized CSVs to `data/processed/liar/` and summary reports to `outputs/tables/`.

### Step 4: Run the Unit Tests
```bash
pytest tests/
```
