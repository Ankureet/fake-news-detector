# Fake News Detection Robustness Framework (`ShiftObservatory`)

**Author:** Ankureet Cheema (School of Computer Science and Engineering, Lovely Professional University)  
**Live Demo Console:** `http://127.0.0.1:5000/test-article`  
**Main Dashboard:** `http://127.0.0.1:5000`

> This README is written in **simple, everyday language** so you can easily understand every part of the project and answer any question your teacher/panel asks during your viva or demo.

---

## 1. What Is This Project About? (30-Second Explanation)

If you ask a normal fake-news machine learning model to check news from a **shuffled random test split**, it usually looks very accurate.  
**Why?** Because the training set and test set accidentally share the **same politicians, same breaking-news event names, or even duplicate sentences**. The model cheats by memorizing words like *"Sydney"*, *"Charlie Hebdo"*, or speaker styles instead of actually learning what misinformation looks like.

**This project proves and measures that problem.**  
We built a **4-step "Shift Ladder" (`R0` → `R1` → `R2` → `R3`)** to test how much a fake news model drops in accuracy when we take away those shortcuts—testing it on **unseen speakers (`R1`)**, **unseen crisis events (`R2`)**, and **future time periods (`R3`)**—and built a **Flask web dashboard + live article tester (`/test-article`)** so anyone can inspect the audits, charts, and live word-by-word predictions.

---

## 2. The 4-Step Shift Ladder (`R0` to `R3`) Explained Simply

| Step | Name | Dataset | What It Tests (In Simple Words) | Zero-Overlap Rule |
| :--- | :--- | :--- | :--- | :--- |
| **`R0`** | **Random Split (Baseline)** | LIAR | Normal `70% Train / 10% Val / 20% Test` split, while keeping duplicate/near-duplicate sentences together. | No duplicate sentence crosses splits |
| **`R1`** | **Source-Disjoint** | LIAR | Can the model judge claims from **new speakers/politicians** it has never seen before? | `0` shared speakers between Train, Val, and Test |
| **`R2`** | **Event-Disjoint** | PHEME | Can the model detect rumours from **brand-new breaking news events** it was never trained on? | `0` shared crisis events (`6` Train, `1` Val, `2` Test) |
| **`R3`** | **Temporal Forward-Chaining** | PHEME | Trained only on **past tweets (2014)** and tested on **future tweets (2015)**—like real-world deployment. | Strictly chronological (`Max Train ≤ Min Val ≤ Min Test`) |

> **Important Rule:** We **never** compare LIAR (`R0`) directly against PHEME (`R2`/`R3`) because LIAR is formal political fact-checking while PHEME is short Twitter crisis rumours. We always compare **LIAR vs. LIAR** (`R0 → R1`) and **PHEME vs. PHEME** (`R0 → R2 → R3`).

---

## 3. Datasets Used (Exact Facts & Numbers)

1. **LIAR Dataset (PolitiFact Political Claims)**
   - **Size:** `12,836` political statements (`10,269` train, `1,284` valid, `1,283` test).
   - **Label Mapping (Wang 2017 standard):** LIAR originally has 6 labels. We convert them to binary:
     - **Fake (`1`)**: `pants-fire`, `false`, `barely-true`
     - **Real (`0`)**: `half-true`, `mostly-true`, `true`
   - **What our audit found:** `17` duplicate rows inside train, `9` exact statements leaking between train and valid/test, and strong speaker bias ($\chi^2 = 649.73$, Cramér's $V = 0.3724$) across `2,916` speakers.

2. **PHEME Dataset (Twitter Crisis Rumours)**
   - **Size:** `1,705` verified rumour source tweets extracted from `PHEME_veracity.tar.bz2` across **9 real-world events** (`ferguson`, `ebola-essien`, `ottawashooting`, `prince-toronto`, `gurlitt`, `sydneysiege`, `charliehebdo`, `putinmissing`, `germanwings-crash`).
   - **Label Mapping:** Verified `true` rumours = **Real (`0`)**, verified `false` rumours = **Fake (`1`)**. Unverified threads and non-rumours are excluded.
   - **Timeline:** Spans `229.85 days` (`2014-08-09` to `2015-03-27` UTC) with **100% valid timestamps** (`0` missing).

---

## 4. How We Built It (Step-by-Step Workflow)

1. **Step 1 — Standardize & Clean Text (`src/config.py`, `src/preprocessing.py`)**
   - Put both datasets into the same 14-column schema and lock `random_state = 42` for reproducibility.
   - Run `clean_text_statement()`: fixes weird Unicode characters (`NFKC`), replaces website links with `[URL]`, replaces `@mentions` with `[USER]`, and cleans extra spaces—without deleting real words.
2. **Step 2 — Duplicate Grouping & Bias Audit (`results/audit/`)**
   - Use **Disjoint Set Union (DSU)** clustering with MinHash similarity ($J \ge 0.80$) so near-duplicate claims never split across Train and Test (`12,808` clusters in LIAR; `1,641` clusters in PHEME).
   - Audit missing values, top speakers, topic overlap (`JSD = 0.0125`), and shortcut words (`PMI`).
3. **Step 3 — Build & Tune the Machine Learning Model (`src/models_lr.py`, `models_r1.py`, `models_r2.py`, `models_r3.py`)**
   - **Text to Numbers (`TfidfVectorizer`):** Word unigrams & bigrams `(1, 2)`, `min_df=2`, `sublinear_tf=True`, `L2` normalization.
   - **Classifier (`LogisticRegression`):** `class_weight="balanced"`, `solver="lbfgs"`, `max_iter=1000`, `random_state=42`.
   - **Tuning Rule:** We test `C` in `[0.01, 0.1, 1.0, 10.0, 100.0]` **only on the Validation split** using **Macro-F1**, and touch the Test split **only once** at the end.
4. **Step 4 — Save Everything & Build the Web App (`app.py`, `gui/`)**
   - Every trained model is saved as a `.joblib` file (`results/models/`), and every metric/chart is saved to `results/metrics/` and `results/graphs/`.
   - The Flask dashboard reads those real files dynamically (never hardcoded) and powers `/test-article` for live predictions.

---

## 5. Key Results (What Happened?)

| Dataset | Protocol | Selected `C` | Macro-F1 | Accuracy | Change vs `R0` | What It Means |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **LIAR** | `R0` Random | `0.01` | **0.6167** | `0.6188` | Baseline | Normal shuffled political claims |
| **LIAR** | `R1` Source-Disjoint | `1.0` | **0.6124** | `0.6170` | **-0.70%** | Barely drops because model only reads text, not speaker names |
| **PHEME** | `R0` Random (Ref.) | `10.0` | **0.8749** | `0.8856` | Baseline | Looks super accurate only because events overlap! |
| **PHEME** | `R2` Event-Disjoint | `10.0` | **0.5051** | `0.5933` | **-42.27%** | Huge drop when tested on unseen events (`charliehebdo`, `ferguson`) |
| **PHEME** | `R3` Temporal Forward | `100.0` | **0.4219** | `0.5279` | **-51.78%** | Fake recall collapses to **10.97%** (`138/155` future fakes missed!) |

**Why did `R3` fail so badly on Fake news?**  
In the 2015 test window, a brand-new event occurred (**Germanwings plane crash**). Words like *"Germanwings"* or *"Lubitz"* never existed in the 2014 training data, so the linear classifier had no Fake weights for them and defaulted to predicting **Real** (`87.63%` Real recall vs. `10.97%` Fake recall).

---

## 6. Technologies & Libraries Used

| Category | Technology / Library | What It Does in This Project |
| :--- | :--- | :--- |
| **Language** | Python | Core backend, preprocessing, ML experiments, and web server |
| **Data & Math** | `pandas`, `numpy`, `scipy` | Loading TSV/CSV/tar archives, cleaning tables, chi-square & JSD stats |
| **Machine Learning** | `scikit-learn`, `joblib` | `TfidfVectorizer`, `LogisticRegression`, `Pipeline`, metrics, saving `.joblib` models |
| **Backend Web** | `Flask` (`app.py`) | Serves 11 dashboard pages, REST APIs (`/api/predict`), and file downloads |
| **Frontend UI** | HTML5, Jinja2, CSS3, JavaScript, `Chart.js` | Custom editorial dashboard (`ShiftObservatory`), radar/bar/line charts, `/test-article` console |
| **Charts & PDFs** | `matplotlib`, `seaborn`, `reportlab` | Generates high-res PNG plots and downloadable 6-page PDF research paper |
| **Testing** | `pytest` | Unit tests for dataset loading, label mapping, and duplicate checks (`tests/`) |

---

## 7. How `http://127.0.0.1:5000/test-article` Works

When you paste a headline/article or upload a `.txt` file on `/test-article`:
1. **Same Cleaning as Training:** `gui/predictor.py` passes your text through `clean_text_statement()` so there is zero mismatch between training and testing.
2. **Model Inference:** Loads the chosen `.joblib` pipeline (`R2` Event-Disjoint by default, or `R3`, `R0`, `R1`) and calculates Real vs. Fake probabilities via `predict_proba()`.
3. **Word-Level Explanation:** Multiplies each word's TF-IDF score by its Logistic Regression weight ($w_i = \beta_i \times \text{TF-IDF}$) and displays the **top 8 words** pushing the prediction toward Real (`w < 0`) or Fake (`w > 0`).
4. **Compare All 4 (`R0–R3`) Button:** Calls `/api/predict` for all four models simultaneously so your teacher can watch how `R0`, `R1`, `R2`, and `R3` agree or disagree on the exact same sentence!

---

## 8. Viva / Teacher Q&A Cheat Sheet

**Q1. Why did you use TF-IDF + Logistic Regression instead of BERT or deep learning?**  
> **Answer:** "Sir, our main goal is to **measure and explain distribution shift and lexical shortcuts**, not just maximize a black-box score. With TF-IDF + Logistic Regression, every decision is 100% interpretable—we can inspect the exact n-gram weights on `/test-article` and prove that the model memorizes event words. Also, it trains deterministically in seconds on CPU, and our research scope cleanly stops at `R3` while documenting BERT and `R4` as future work."

**Q2. Why did you use Macro-F1 instead of just Accuracy?**  
> **Answer:** "Because classes are imbalanced—for example, in PHEME `R3`, if a model predicts almost everything as Real, Accuracy still looks like `52.8%`, hiding the fact that Fake recall collapsed to `10.97%`. Macro-F1 averages Real F1 and Fake F1 equally, so it immediately exposes when one class fails."

**Q3. Why is LIAR `R1` drop so small (`-0.70%`), while PHEME `R2`/`R3` drops are huge (`-42%` / `-52%`)?**  
> **Answer:** "Two reasons. First, in LIAR `R1` we excluded speaker names from the model input and Fake/Real claims cover similar political topics (`JSD = 0.0125`), so unseen speakers didn't hurt much. Second, in PHEME each crisis event is a short burst with unique nouns and hashtags—and 4 out of 9 events are 100% Fake or 0% Fake—so when the event or timestamp changes in `R2`/`R3`, the vocabulary shifts completely."

**Q4. How did you prevent data leakage?**  
> **Answer:** "Three ways: (1) we used Disjoint Set Union (DSU) clustering with MinHash ($J \ge 0.80$) so exact and near-duplicate texts never appear in both train and test; (2) we wrote automated verification asserts for `0` speaker overlap in `R1`, `0` event overlap in `R2`, and strict timestamp ordering in `R3`; and (3) we tuned hyperparameter `C` strictly on Validation, never on Test."

**Q5. What is the difference between `R2` and `R3`?**  
> **Answer:** "`R2` tests **Event Shift** (6 events in Train, 1 event in Val, 2 completely separate events in Test, regardless of date). `R3` tests **Temporal Shift** using chronological forward-chaining—training strictly on older 2014 tweets and testing strictly on newer 2015 tweets. Notice in `R3` that time drift is naturally coupled with new events like the 2015 Germanwings crash."

**Q6. Does `/test-article` fact-check news on Google?**  
> **Answer:** "No sir, and we explicitly show a disclaimer on the page. It is a statistical pattern model trained on LIAR and PHEME, not a live fact-checking search engine. It shows what trained ML classifiers predict—and why they can be fooled by wording."

**Q7. Why are `class_weight="balanced"` and `sublinear_tf=True` used?**  
> **Answer:** "`class_weight='balanced'` prevents the classifier from ignoring the minority Fake class during training, and `sublinear_tf=True` applies logarithmic term-frequency scaling (`1 + log(tf)`) so a repeated word doesn't overpower the sentence."

**Q8. How does the dashboard avoid fake or hardcoded numbers?**  
> **Answer:** "Every number on the Overview, Audit, Experiment, Comparison, and PDF report pages is read live from JSON and CSV files inside `results/metrics/` and `results/audit/` by `gui/data_loader.py`."

**Q9. Can you run experiments directly from the UI?**  
> **Answer:** "Yes. `gui/runner.py` uses a `threading.Lock()` and a strict whitelist (`r0`–`r3`) to run the Python experiment scripts in the background without allowing command injection or duplicate concurrent runs, while streaming live logs to the modal console."

**Q10. What are the limitations and future work?**  
> **Answer:** "Limitations are that temporal shift in PHEME is confounded with event novelty, 4 of 9 PHEME events are single-class, and TF-IDF cannot understand deeper semantics or sarcasm. Future work includes `R4` cross-dataset transfer (LIAR → PHEME/FakeNewsNet), fine-tuning BERT under the same zero-overlap splits, and adding retrieval-based evidence checking."

---

## 9. Important Project Files Map

- `app.py` — Main Flask server (routes, APIs, downloads).
- `gui/predictor.py` — Live article cleaning, `.joblib` inference, top-8 token weights.
- `gui/data_loader.py` — Loads persisted metrics, audits, and comparison tables.
- `gui/runner.py` — Safe background experiment runner (`R0`–`R3`).
- `gui/research_paper_gen.py` & `paper/research_paper_6pages.html` — 6-page research paper (PDF / Word `.rtf` / HTML).
- `src/config.py` & `src/preprocessing.py` — Paths, seed `42`, schema, and `clean_text_statement()`.
- `src/models_lr.py`, `models_r1.py`, `models_r2.py`, `models_r3.py` — Experiment pipelines `R0`–`R3`.
- `results/` — Persisted metrics JSONs, confusion matrices, audit files, `.joblib` models, and PNG charts.

---

## 10. How to Run the Project

```bat
cd /d c:\Users\Hp\Desktop\fake_news_robustness
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open:
- **Dashboard Overview:** `http://127.0.0.1:5000`
- **Live Article Tester:** `http://127.0.0.1:5000/test-article`
- **6-Page Research Paper (PDF):** `http://127.0.0.1:5000/download/research-paper`
- **Run Unit Tests:** `pytest tests/`
