# AdPulse — Interview Walkthrough Guide

A concise cheat sheet for explaining **AdPulse** clearly in ad-tech Machine Learning Engineer interviews (e.g., DSP, SSP, ad exchange, and CTR prediction roles).

> **Be upfront first:** All reported metrics come from **100,000 synthetic impressions** (`data_source = "synthetic"`), built to verify the pipeline safely before benchmarking on real Criteo `train.txt`. Never present synthetic metrics as production performance.

---

## 1. 60-Second Project Pitch

> "AdPulse is an end-to-end CTR prediction and advertising analytics platform. It ingests impression logs (supporting both a realistic synthetic schema and Criteo's 40-column headerless TSV format), cleans and aggregates them with PySpark, builds leakage-free chronological features including causal Bayesian-smoothed historical CTR, compares Logistic Regression, Random Forest, and LightGBM on calibration and ranking metrics, exposes SQL analytics for PostgreSQL, and serves live scoring and diagnostics in a 7-page Streamlit + Plotly dashboard."

---

## 2. Six Questions You Will Probably Be Asked

### Q1: How did you prevent data leakage?
1. **Chronological split (70/15/15):** Sorted by `timestamp` so validation and test represent *future* impressions, not randomly shuffled past/future rows.
2. **Causal historical CTR (`HistoricalCTREncoder` in `src/features/engineering.py`):** During training (`fit_transform`), row `i` computes cumulative clicks and impressions strictly from rows `0 .. i-1` (never itself or future rows), smoothed with a running causal global prior. On val/test/live scoring (`transform`), target labels are never read — only frozen training-set aggregates are used.
3. **Fit preprocessors on train only:** `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` live inside a Scikit-learn `ColumnTransformer` fit strictly on `X_train`.
4. **Proof in tests:** `tests/test_features.py` flips labels in both training and test sets and asserts earlier/test features do not change.

### Q2: Why smooth historical CTR instead of using raw `clicks / impressions`?
A brand-new campaign with 1 click out of 1 impression shows raw CTR = `100%`, which is pure noise. Bayesian/Laplace smoothing shrinks small counts toward the global prior:

$$\text{smoothed\_ctr} = \frac{\text{prior\_clicks} + m \cdot \bar{p}}{\text{prior\_imps} + m}$$

With $m = 20$ and $\bar{p} \approx 0.048$, 1/1 shrinks to $(1 + 0.96) / 21 \approx 9.3\%$, while a mature campaign with 10,000 impressions is barely moved.

### Q3: Why wasn't accuracy your main metric?
On our held-out test set (`15,000` impressions, **`4.947%` CTR**):
- A **constant baseline** predicting zero clicks gets **`95.05%` accuracy** — higher than every trained model (`88.5%`–`90.0%`) — yet has **`0.0%` recall** and catches zero clicks!
- In real-time bidding, expected impression value scales directly with calibrated click probability (`pCTR`), so we optimize and select models by **Log Loss** (and check **Brier score** + **reliability diagram**), alongside **PR-AUC** and **ROC-AUC** for ranking.

### Q4: Why did Logistic Regression beat LightGBM on Log Loss and calibration?
- On our 100k synthetic test set:
  - **Logistic Regression:** `val_log_loss = 0.17767` (winner), `test_log_loss = 0.18134`, `Brier = 0.04519`, `ROC-AUC = 0.72284`, `mean_pred = 4.969%` vs actual `4.947%` (`1.41s`).
  - **LightGBM:** `test_log_loss = 0.18224`, `Brier = 0.04527`, `ROC-AUC = 0.71392`, **`PR-AUC = 0.13394`**, **`F1 = 0.20112`**, `mean_pred = 5.261%` (`3.32s`).
  - **Random Forest:** `test_log_loss = 0.18425`, `Brier = 0.04546`, `ROC-AUC = 0.70784`, `mean_pred = 5.507%` (`33.83s`).
- Why? The click-generating process is primarily additive in log-odds once we explicitly engineered key interactions (`device_x_format`, `format_x_position`, `campaign_x_publisher`), and regularized logistic regression directly minimizes cross-entropy (Log Loss). I also chose the winning model using **validation** Log Loss so the test set stayed unbiased.

### Q5: What real debugging problem did you hit?
- **`lightgbm 4.7.0` Windows crash:** Running `lightgbm 4.7.0` in the same process as scikit-learn models triggered a C-level `OSError: access violation reading 0x0000000000000000` inside `LGBM_DatasetSetField`. Instead of burying it with hacks, I isolated the crash and pinned `lightgbm>=4.0.0,<4.7.0` (`4.6.0`), resolving it cleanly across all tests and 100k-row training.
- **Windows PySpark Parquet writes:** Without Hadoop `winutils.exe`, Spark cannot use its native Hadoop writer. Rather than installing unofficial binaries, `write_parquet_safe()` keeps all transforms/aggregations inside Spark's JVM and falls back to PyArrow only for the final local save (clearly logged as `pyarrow_windows_fallback`).

### Q6: What are the limitations, and how would you scale this in production?
- **Current limitations:** Synthetic data (needs real Criteo benchmark), single-machine Spark `local[*]` (not cluster throughput), batch offline scoring (not low-latency RTB serving).
- **Production evolution:** Distributed Spark cluster reading partitioned Parquet/object storage; **feature store** (e.g., Redis/online KV store) for low-latency rolling CTR counters; streaming ingestion (Kafka/Flink) for real-time updates; **out-of-core hashing / Factorization Machines or DeepFM** for ultra-high-cardinality IDs; and strict **latency + drift monitoring** with periodic calibration checks.
