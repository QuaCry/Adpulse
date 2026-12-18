# AdPulse — Advertising Intelligence, CTR Prediction & Analytics Platform

AdPulse is an end-to-end **Advertising Intelligence, Click-Through Rate (CTR) Prediction, and Analytics Platform** built as a learning-focused, interview-ready Machine Learning Engineering portfolio project.

## Problem Statement

In digital advertising, an ad platform evaluates millions of ad impressions (opportunities to show an ad) and must estimate the probability that a user will click on a given ad:

$$P(\text{Click} = 1 \mid \text{Advertising Features})$$

Accurate CTR prediction helps ad-tech systems show more relevant ads, prioritize better-performing placements, and understand campaign, publisher, device, and time trends objectively.

> **Important Scope Notes:**
> - **No fabricated revenue or eCPM:** Neither is calculated unless a dataset contains actual revenue columns.
> - **Explicit synthetic labeling:** All development/testing outputs below come from AdPulse's reproducible **synthetic** dataset (`data_source = "synthetic"`), **not** real-world ad traffic.

## Architecture

```mermaid
flowchart LR
    A["CSV / Criteo TSV / Synthetic Generator"] --> B["Module 1: Ingestion & Validation (Pandas)"]
    B --> C["Module 2: Cleaning & Aggregation (PySpark)"]
    C --> D["Module 3: Leakage-Free Feature Engineering"]
    D --> E["Module 4: ML Training & Evaluation (LogReg, RF, LightGBM)"]
    C --> F["Module 5: SQL Analytics & PostgreSQL"]
    E --> G["Module 6: Streamlit + Plotly Dashboard"]
    F --> G
```

*An optional FastAPI service (`src/api/`) is intentionally omitted from v1 to keep the core pipeline simple and maintainable.*

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| Core | Python 3.11, SQL, Pandas 2.3, NumPy 1.26, PyArrow 17 |
| Big Data Processing | PySpark 3.5.10 (local mode, Temurin JDK 17) |
| Machine Learning | Scikit-learn 1.6.1, LightGBM 4.6.0, Joblib |
| Database & Analytics | PostgreSQL 18 (SQLAlchemy 2.1 + `psycopg2-binary`) |
| Dashboard | Streamlit 1.68, Plotly 6.9 |
| Testing & Config | Pytest 8.4, PyYAML, `python-dotenv` |

*`lightgbm` is pinned `<4.7.0` (`4.6.0`) in `requirements.txt` because `lightgbm 4.7.0` hit a reproducible Windows native access violation inside `LGBM_DatasetSetField` during testing.*

## Dataset Information

### Primary Real-World Dataset: Criteo Display Advertising Challenge
- Source: https://www.kaggle.com/c/criteo-display-ad-challenge
- Format: Tab-separated, headerless `train.txt` with 40 columns: `click` (`0`/`1`), `I1`–`I13` (integers), `C1`–`C26` (hashed categoricals).
- Setup: Download `train.txt` to `data/raw/train.txt` (git-ignored). Do **not** commit large datasets to GitHub. Run with `--schema criteo --max-rows 50000` first to keep local iteration fast.

### Development & Testing Dataset: Synthetic Generator
- Generated via `python -m scripts.generate_data` into `data/synthetic/impressions_synthetic.csv` (git-ignored).
- Includes realistic ad-tech analytics columns (`timestamp`, `campaign_id`, `publisher_id`, `device_type`, `os`, `browser`, `country`, `ad_format`, `ad_slot_position`, `session_depth`, `click`, `data_source="synthetic"`).
- Click propensity is modeled via logistic log-odds combining entity quality, device, format, slot position, evening hours, ad fatigue (`session_depth`), and non-linear interactions (`mobile` + `interstitial`, `video` + `top`), plus 2% injected missingness in optional columns to test data cleaning.

## Verified Experimental Results (Synthetic Data Only)

> **Warning:** All numbers below were measured on **100,000 synthetic development impressions** (`seed=42`, `4,802` clicks, `4.8020%` overall CTR), **NOT** real Criteo or production traffic.

### Pipeline Verification
- **Module 1 (Ingestion & Generator):** `100,000` rows generated, schema `VALID`, `0` rows dropped, injected nulls: `browser=1,998`, `country=2,057`, `session_depth=1,902`.
- **Module 2 (PySpark `3.5.10`, `local[*]`, `partitions=4`):** `100,000` → `100,000` rows (`24.83s`), `4,802` clicks (`4.8020%` CTR), written via `pyarrow_windows_fallback` (`processed_impressions.parquet` ≈ 1.93 MB).
- **Module 3 (Feature Engineering):** Chronological split (`70,000` train / `15,000` val / `15,000` test), cyclical time encodings, interaction features, and strictly causal smoothed historical CTR features (`smoothing=20.0`). Label-flipping tests confirm zero target leakage.

### Held-out Test Set Model Comparison (`15,000` future impressions, `4.947%` CTR)

Models are compared on the same chronological split; the winner (`*`) is chosen by **lowest validation Log Loss** so the test set remains unbiased.

| Model | ROC-AUC | PR-AUC | Log Loss | Brier | Precision | Recall | F1 | Accuracy | Mean Pred CTR | Train Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant Train CTR Baseline | 0.50000 | 0.04947 | 0.19698 | 0.04702 | 0.00000 | 0.00000 | 0.00000 | **0.95053** | 4.766% | 0.00s |
| **Logistic Regression \*** (`val_log_loss=0.17767`) | **0.72284** | 0.13226 | **0.18134** | **0.04519** | 0.16007 | 0.23989 | 0.19202 | 0.90013 | **4.969%** | **1.41s** |
| Random Forest (`val_log_loss=0.18122`) | 0.70784 | 0.13103 | 0.18425 | 0.04546 | 0.14904 | **0.28302** | 0.19526 | 0.88460 | 5.507% | 33.83s |
| LightGBM (`val_log_loss=0.17812`) | 0.71392 | **0.13394** | 0.18224 | 0.04527 | **0.16187** | 0.26550 | **0.20112** | 0.89567 | 5.261% | 3.32s |

**Key takeaway:** The constant baseline achieves the **highest accuracy (`95.05%`)** while finding **0.0%** of real clicks — demonstrating why **Log Loss**, **PR-AUC**, and **ROC-AUC** are essential for imbalanced CTR prediction. Logistic Regression won on calibrated probability quality (Log Loss) and ROC-AUC on this dataset because the underlying log-odds structure is mostly additive once explicit interaction features are engineered, while LightGBM achieved the best PR-AUC and F1.

## Project Structure

```text
.
├── app.py                   # Streamlit dashboard (7 interactive sections)
├── configs/config.yaml      # Central paths, source mode, random seed
├── dashboard/charts.py      # Reusable Plotly chart builders (incl. calibration diagram)
├── data/
│   ├── sample/              # 200-row synthetic sample CSV for quick schema inspection
│   └── raw/ synthetic/ processed/  # git-ignored working directories
├── docs/INTERVIEW_GUIDE.md  # Concise ad-tech MLE interview walkthrough
├── models/                  # Saved .joblib models, encoder, metadata.json, metrics.json
├── scripts/
│   ├── run_pipeline.py      # One-command runner (generate -> PySpark -> train)
│   ├── generate_data.py     # Generate & validate synthetic dataset
│   ├── run_processing.py    # Run PySpark cleaning & aggregations
│   ├── train_models.py      # Train, evaluate & compare all 3 CTR models
│   └── load_postgres.py     # Load processed Parquet into PostgreSQL & verify SQL
├── src/
│   ├── config.py            # YAML loader & root-relative path helper
│   ├── ingestion/           # Module 1: schema, loader, synthetic generator
│   ├── processing/          # Module 2: SparkSession factory & PySpark pipeline
│   ├── features/            # Module 3: chronological split, HistoricalCTREncoder, ColumnTransformer
│   ├── models/              # Module 4: training, evaluation, inference
│   └── analytics/           # Module 5: ANSI SQL queries, queries.sql, PostgreSQL loader
├── tests/                   # Pytest unit & integration tests across Modules 1–5
├── .env.example             # PostgreSQL environment variable template
├── requirements.txt
└── README.md
```

## Quickstart (Windows PowerShell)

1. **Create & activate `.venv`, then install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   *(Requires Java JDK 11 or 17 for PySpark — Eclipse Temurin JDK 17 LTS recommended.)*

2. **Run the full pipeline in one command (generate → PySpark → train):**
   ```powershell
   python -m scripts.run_pipeline
   # Or run each stage individually:
   # python -m scripts.generate_data
   # python -m scripts.run_processing
   # python -m scripts.train_models
   ```
   *(Optional Criteo subset once `train.txt` is downloaded to `data\raw\train.txt`:)*
   ```powershell
   python -m scripts.run_pipeline --schema criteo --input data\raw\train.txt --max-rows 50000
   ```

3. **(Optional) Load into PostgreSQL (Module 5):**
   Copy `.env.example` to `.env`, set your PostgreSQL credentials, create database `adpulse`, and run:
   ```powershell
   python -m scripts.load_postgres
   ```
   *If `.env` is not configured, the dashboard automatically serves the real processed Parquet data through the exact same ANSI SQL queries using in-memory SQLite, and displays the active backend clearly.*

4. **Launch the Streamlit dashboard (Module 6):**
   ```powershell
   streamlit run app.py
   ```

5. **Run all automated tests (28 tests across ingestion, PySpark, features, ML, Criteo, and SQL):**
   ```powershell
   python -m pytest -v
   ```

## Limitations & Future Improvements

- **Synthetic vs. real data:** Current reported metrics come from synthetic data. Benchmarking on a real Criteo subset (`data/raw/train.txt`) is the natural next step once downloaded.
- **Local PySpark:** `local[*]` demonstrates PySpark's DataFrame API and partitioning on one laptop, **not** cluster-scale processing of hundreds of billions of records.
- **Windows Parquet write fallback:** Without Hadoop `winutils.exe`, `write_parquet_safe()` executes all processing in PySpark and uses PyArrow only for the final local save.
- **PostgreSQL credentials:** Live PostgreSQL loading requires copying `.env.example` to `.env` with local DB credentials and creating the `adpulse` database.
- **Future improvements:** Criteo high-cardinality feature hashing/frequency encoding, probability calibration plots (reliability diagram), hyperparameter tuning, and an optional FastAPI prediction endpoint.
