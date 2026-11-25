# Dataset Quality and Bias Audit Report (LIAR Benchmark)

**Generated:** Automated Audit Module  
**Random Seed:** 42 (Reproducible Deterministic Execution)  

---

## 1. Executive Summary

This report presents a thorough quality, bias, and shortcut vulnerability audit of the LIAR fake news benchmark dataset (Wang, ACL 2017). The audit evaluates feature completeness, duplicate redundancies, label balance, source concentration, label-source statistical dependence, topic divergence, and lexical shortcuts to ensure that downstream evaluations in the **Robustness Framework** are scientifically sound.

---

## 2. Dataset Size and Metadata Completeness

- **Total Records:** 12836
- **Splits:**
  - `TRAIN`: 10269 rows, 18 columns (10749.55 KB)
  - `VALID`: 1284 rows, 18 columns (1345.97 KB)
  - `TEST`: 1283 rows, 18 columns (1342.37 KB)

### Metadata Integrity Distinction:
- **Missing in Existing Features:** Features such as `speaker_job` and `state_info` contain missing values where PolitiFact had no registered role for the speaker. These are safely populated with `"unknown"`.
- **Systematically Unavailable Metadata:** The raw LIAR benchmark TSV **does not contain publication timestamps**. In compliance with scientific integrity rules, timestamps are recorded as `None` rather than fabricated.

---

## 3. Duplicate and Cross-Split Leakage Audit

- **Exact Duplicate Statements Within Splits:**
  - Train: 17
  - Valid: 0
  - Test: 0
- **Verbatim Cross-Split Leakage (Train vs Valid/Test):** 9
- **Near-Duplicate Statements (MinHash/LSH, Jaccard $\ge 0.8$):** 11 pairs identified in the training corpus.

> [!WARNING]
> Verbatim or near-duplicate statements shared between the training set and evaluation sets artificially inflate model test accuracy. These have been indexed in `results/audit/exact_duplicates_audit.csv`.

---

## 4. Class Distribution & Imbalance Analysis

- **Split `TRAIN`:** Fake = 4497 (43.79%), Real = 5772 (56.21%) | Imbalance Ratio = 1.284 | Class Entropy = 0.9889 bits
- **Split `VALID`:** Fake = 616 (47.98%), Real = 668 (52.02%) | Imbalance Ratio = 1.084 | Class Entropy = 0.9988 bits
- **Split `TEST`:** Fake = 556 (43.34%), Real = 727 (56.66%) | Imbalance Ratio = 1.308 | Class Entropy = 0.9871 bits

---

## 5. Source Concentration & Entropy Analysis

- **Unique Sources / Speakers:** 2916
- **Shannon Entropy of Sources:** 9.6502 bits (Normalized: 0.8384)
- **Herfindahl-Hirschman Index (HHI):** 61.87
- **Gini Coefficient:** 0.6407

A higher Gini coefficient indicates heavy concentration where a small cluster of prominent public figures accounts for a disproportionate share of all statements.

---

## 6. Label-Source Statistical Dependence

- **Chi-Square Statistic ($\chi^2$):** 649.73 (p-value: 4.156325464593267e-83)
- **Cramér's V:** 0.3724
- **Mutual Information $I(S; Y)$:** 0.106 bits
- **Shortcut Vulnerability Level:** **HIGH (Models can exploit speaker identity as a spurious shortcut)**

> [!NOTE]
> Significant Cramér's V ($p < 0.05$) indicates that speaker identity alone provides predictive signal for the veracity label. Downstream models must be tested with **Source-Only Classifiers** and **Entity Masking** (Module 5) to verify they do not merely memorize speaker reputations.

---

## 7. Topic Divergence (Jensen-Shannon Divergence)

- **Unique Subject Topics:** 142
- **Jensen-Shannon Divergence (Fake vs Real):** 0.0125
- **Interpretation:** Low topic shift (Fake and Real discuss similar themes)

---

## 8. Lexical Shortcuts (Pointwise Mutual Information)

Pointwise Mutual Information (PMI) identifies vocabulary words with an unusually high probability of co-occurring with a particular class label:
$$PMI(w, y) = \log_2 \frac{P(w, y)}{P(w) P(y)}$$

- **Top Fake Shortcuts:** ken, face, radical, hikes, murphy, frank, bureaucrats, benghazi, groups, talking
- **Top Real Shortcuts:** twenty, bottom, decades, share, nationally, vetoed, statewide, region, worth, wealth

These tokens are saved in `results/audit/lexical_pmi_shortcuts.csv`.

---

## 9. Generated Visualizations

The following charts are saved in `results/graphs/`:
1. `class_distribution.png`: Binary class distribution across train/valid/test splits.
2. `missing_values.png`: Completeness of features and documentation of unavailable metadata.
3. `source_distribution.png`: Frequency distribution of top statement originators.
4. `duplicate_analysis.png`: Breakdown of exact duplicates, near-duplicates, and leakage.
5. `topic_distribution.png`: Comparative topic counts between Fake and Real statements.
6. `most_label_associated_words.png`: Top lexical shortcut tokens by PMI.
