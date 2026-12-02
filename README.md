# Tata Play Subscriber Retention & Support Copilot

## Overview

This project implements an end-to-end subscriber retention and customer support system using synthetic Tata Play subscriber data.

The project consists of four integrated components:

- Part A: Data auditing, cleaning, SQLite storage and SQL analytics.
- Part B: Subscriber churn prediction and cost-sensitive decision-making.
- Part C: Customer segmentation, recharge prediction and revenue-at-risk estimation.
- Part D: LLM-powered ticket classification, structured extraction, policy retrieval and retention recommendations.

The system uses Python, pandas, NumPy, SQLite, scikit-learn, LangChain, Pydantic and ChromaDB.

All subscriber records are synthetic and do not represent real Tata Play customers.

## Reproduce

Run the following commands from the repository root using Python 3.11.

1. Create the virtual environment: `python -m venv .venv`
2. Activate the environment on Windows: `.\.venv\Scripts\Activate.ps1`
3. Install dependencies: `python -m pip install -r requirements.txt`
4. Generate synthetic data: `python generate_data.py`
5. Audit raw data: `python src/data_audit.py`
6. Clean the datasets: `python src/data_cleaning.py`
7. Create the SQLite database and execute SQL queries: `python src/database.py`
8. Validate engineered features: `python src/features.py`
9. Train and evaluate churn models: `python src/churn_prediction.py`
10. Generate customer segments: `python src/segmentation.py`
11. Train spend models and generate retention priorities: `python src/spend_prediction.py`

Additional reproduction commands will be added as Parts B, C and D are implemented.

## Part A

### A1. Environment and data generation

The implementation uses Python 3.11.15 and SQLite 3.53.1. Dependencies are recorded in requirements.txt.

The supplied generate_data.py and mock_llm.py files are retained without modification.

The generated datasets contain 2,415 subscriber rows, 13,055 recharge rows, 150 support tickets and five policy files.

### A2. Raw data audit

**Subscribers dataset:** 2,415 rows × 17 columns.

| Column | Data type | Missing count | Missing percentage |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.00% |
| city | str | 0 | 0.00% |
| plan_id | str | 0 | 0.00% |
| tenure_months | int64 | 0 | 0.00% |
| age | float64 | 99 | 4.10% |
| payment_mode | str | 116 | 4.80% |
| auto_renew | str | 0 | 0.00% |
| add_on_count | int64 | 0 | 0.00% |
| monthly_recharge_inr | int64 | 0 | 0.00% |
| hours_watched_per_week | float64 | 0 | 0.00% |
| hd_hours_per_week | float64 | 0 | 0.00% |
| sports_hours_per_week | float64 | 0 | 0.00% |
| channels_watched | int64 | 0 | 0.00% |
| support_calls_90d | int64 | 0 | 0.00% |
| closure_request_logged | str | 0 | 0.00% |
| next_cycle_recharge_inr | float64 | 516 | 21.37% |
| churned | int64 | 0 | 0.00% |

**Subscriber data quality findings**

| Metric | Observed value |
|---|---:|
| Total rows | 2,415 |
| Exact duplicate rows | 15 |
| Distinct subscriber IDs | 2,400 |
| Missing ages | 99 |
| Ages outside 10–100 | 6 |
| Missing payment modes | 116 |
| Distinct raw city spellings | 22 |
| Distinct raw auto-renew spellings | 6 |
| Missing next-cycle recharge values | 516 |

**Recharges dataset:** 13,055 rows × 6 columns.

| Column | Data type | Missing count | Missing percentage |
|---|---|---:|---:|
| recharge_id | str | 0 | 0.00% |
| subscriber_id | str | 0 | 0.00% |
| recharge_date | str | 0 | 0.00% |
| amount_inr | str | 0 | 0.00% |
| status | str | 0 | 0.00% |
| channel | str | 0 | 0.00% |

**Recharge data quality findings**

| Metric | Observed value |
|---|---:|
| Total rows | 13,055 |
| Exact duplicate rows | 60 |
| Distinct recharge IDs | 12,995 |
| Non-numeric recharge amounts | 366 |
| Distinct raw status spellings | 6 |
| Orphan recharge records | 10 |

All 15 raw data audit checkpoints passed.

### A3. Subscriber data cleaning

| Cleaning rule | Records affected |
|---|---:|
| Remove exact duplicate rows | 15 |
| Standardize city names | 892 |
| Standardize auto-renew values | 695 |
| Replace ages outside 10–100 with NaN | 6 |

City names were standardized by trimming whitespace, ignoring case and mapping historical names and abbreviations to canonical city names.

Bangalore was mapped to Bengaluru, Bombay to Mumbai, Madras to Chennai, Calcutta to Kolkata, New Delhi to Delhi and Hyd to Hyderabad.

Auto-renew values were standardized to Yes and No.

**Clean subscriber statistics**

| Metric | Value |
|---|---:|
| Total subscribers | 2,400 |
| Missing ages | 104 |
| Missing payment modes | 114 |
| Missing next-cycle recharge values | 514 |
| Churned subscribers | 514 |
| Retained subscribers | 1,886 |
| Churn rate | 21.42% |

**City distribution**

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

**Auto-renew distribution**

| Auto-renew | Subscribers |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |

No missing-value imputation was performed in Part A. Missing values are preserved so that imputation can be fitted exclusively on training data within the Part B preprocessing pipeline, preventing information leakage from validation and test datasets.

### A4. Recharge data cleaning

| Cleaning rule | Records affected |
|---|---:|
| Remove exact duplicate rows | 60 |
| Remove orphan recharge records | 10 |
| Standardize recharge statuses | 5,099 |
| Reconstruct invalid recharge amounts | 364 |
| Parse recharge dates | 12,985 |

Non-numeric recharge amounts were reconstructed using the corresponding subscriber's monthly_recharge_inr value, as specified by the business rule.

Recharge statuses were standardized to lowercase, and recharge dates were parsed and stored in YYYY-MM-DD format.

The plans dataset was copied without modification.

**Clean recharge statistics**

| Metric | Value |
|---|---:|
| Total recharge records | 12,985 |
| Successful recharges | 11,442 |
| Failed recharges | 1,422 |
| Pending recharges | 121 |
| Missing recharge amounts | 0 |
| Orphan recharge records | 0 |
| Total successful recharge revenue | INR 6,457,573 |

All 16 cleaning validation checks passed.

### A5. SQLite database

The cleaned datasets were stored in data/tataplay.db using pandas DataFrame.to_sql and Python's sqlite3 module.

| Table | Records |
|---|---:|
| plans | 6 |
| subscribers | 2,400 |
| recharges | 12,985 |

Unique indexes were created for plan_id, subscriber_id and recharge_id in their respective tables. Relationships between the tables were validated before insertion.

The SQLite PRAGMA integrity_check returned ok.

All four analytical queries are stored in sql/queries.sql.

#### Q1 — Revenue by plan

| Plan | Total revenue (INR) | Average recharge (INR) | Distinct subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Total successful recharge revenue: INR 6,457,573.

An independent pandas merge and groupby operation confirmed the Premium plan results: INR 1,471,199 total revenue, INR 860.35 average recharge and 339 distinct subscribers.

#### Q2 — Subscribers without successful recharges

| Metric | Count |
|---|---:|
| Subscribers without successful recharges | 76 |
| Subscribers with zero tenure among them | 68 |

An INNER JOIN would silently exclude subscribers who have no matching successful recharge records. A LEFT JOIN preserves these subscribers, allowing them to be identified by filtering for NULL recharge identifiers.

#### Q3 — Subscriber ranking within cities

| City | RANK = 1 | ROW_NUMBER = 1 |
|---|---:|---:|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

**First four Kolkata records**

| Subscriber | Total spending (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

RANK is suitable for identifying all tied top spenders because it preserves equal ranks, DENSE_RANK also correctly identifies tied first-place subscribers but differs in subsequent rankings, while ROW_NUMBER excludes tied top spenders by assigning a unique position to each subscriber.

#### Q4 — Running recharge total

Subscriber: TP00010.

| Recharge ID | Date | Amount (INR) | Running total (INR) |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

The subscriber completed five successful recharges with a cumulative total of INR 2,490.

### A6. Validation summary

| Component | Result |
|---|---|
| Raw data audit | 15/15 passed |
| Data cleaning validation | 16/16 passed |
| Database integrity | Passed |
| SQL queries | 4/4 passed |
| Independent pandas cross-check | Passed |

All Part A reference checkpoints were reproduced successfully.

## Part B

### B1. Business problem framing

The objective is to predict whether a subscriber will churn in April 2026 using information available on or before 31 March 2026.

The retention team uses these predictions to identify subscribers requiring proactive intervention.

- Target: churned.
- Problem type: binary classification.
- False-negative cost: INR 1,200.
- False-positive cost: INR 300.
- Total subscribers: 2,400.
- Churned subscribers: 514 (21.42%).
- Retained subscribers: 1,886 (78.58%).

### B2. Feature engineering

Three additional features were derived from recharge history between 1 October 2025 and 31 March 2026.

| Feature | Description | Mean | Missing |
|---|---|---:|---:|
| n_success_6m | Successful recharge count | 4.77 | 0 |
| n_failed_6m | Failed recharge count | 0.59 | 0 |
| recency_days | Days since last successful recharge | 20.66 | 76 |

Subscribers without matching recharge records receive zero recharge counts. Recency remains missing when no successful recharge exists.

The final modelling table contains 2,400 rows and 20 columns, including 16 valid input features, two leakage columns, the subscriber identifier and the target.

**Numerical features:** tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m and recency_days.

**Categorical features:** city, plan_id, payment_mode and auto

## Part C

### C1. K-means clustering

All 2,400 subscribers were clustered using three numerical features:

- tenure_months
- hours_watched_per_week
- monthly_recharge_inr

StandardScaler was used to prevent differences in feature units from dominating Euclidean distances. K-means was fitted with random_state=42 and n_init=10.

Churn labels were excluded from clustering and used only for subsequent segment profiling.

| K | Inertia | Silhouette | Inertia reduction (%) |
|---:|---:|---:|---:|
| 2 | 3728.2189 | 0.4199 | — |
| 3 | 2812.9584 | 0.3464 | 24.5495 |
| 4 | 2193.9332 | 0.3400 | 22.0062 |
| 5 | 1781.0921 | 0.3434 | 18.8174 |
| 6 | 1502.4758 | 0.3440 | 15.6430 |
| 7 | 1292.8304 | 0.3638 | 13.9533 |
| 8 | 1191.4169 | 0.3355 | 7.8443 |

Although K=2 achieves the highest silhouette score, K=4 provides a practical balance between decreasing inertia and business interpretability. Four segments allow the retention team to distinguish premium, loyal, value-conscious and at-risk subscribers.

### C2. Segment profiling

| Segment ID | Segment name | Size | Mean tenure | Mean weekly viewing | Mean recharge (INR) | Churn rate (%) |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Value-Conscious | 593 | 23.5835 | 7.0771 | 301.3255 | 22.4283 |
| 1 | Loyal | 543 | 34.1621 | 22.2389 | 559.7274 | 13.4438 |
| 2 | Premium | 480 | 34.2021 | 33.6390 | 942.3229 | 10.6250 |
| 3 | At-Risk | 784 | 6.3163 | 14.8508 | 513.5077 | 32.7806 |

**Recommended actions**

| Segment | Recommended action |
|---|---|
| Value-Conscious | Recommend affordable plans and relevant add-on packs. |
| Loyal | Reward continued subscription and long-term loyalty. |
| Premium | Provide priority support and personalized premium benefits. |
| At-Risk | Initiate proactive retention outreach. |

The At-Risk segment has the shortest average tenure and the highest observed churn rate. Premium subscribers have the highest average monthly recharge and the lowest observed churn rate.

### C3. Manual assignment of a new subscriber

The new subscriber has a tenure of 4 months, weekly viewing of 15 hours and a monthly recharge of INR 520.

Standardization was calculated manually using z = (x - mean) / standard deviation.

| Feature | Raw value | Mean | Standard deviation | Standardized value |
|---|---:|---:|---:|---:|
| Tenure | 4 | 22.460000 | 15.303351 | -1.206272 |
| Weekly viewing | 15 | 18.359208 | 10.413543 | -0.322581 |
| Monthly recharge | 520 | 557.301250 | 261.045940 | -0.142892 |

Euclidean distance was calculated manually between the standardized subscriber vector and each cluster centroid.

| Segment | Tenure centroid | Viewing centroid | Recharge centroid | Distance |
|---|---:|---:|---:|---:|
| At-Risk | -1.055969 | -0.337899 | -0.166713 | 0.152947 |
| Value-Conscious | 0.073414 | -1.083411 | -0.980578 | 1.708266 |
| Loyal | 0.762852 | 0.372675 | 0.007458 | 2.093665 |
| Premium | 0.767288 | 1.467296 | 1.474919 | 3.117035 |

The nearest centroid belongs to segment 3, At-Risk. The manual assignment agrees exactly with KMeans.predict().

The segment output was saved to outputs/segments.csv with 2,400 rows and columns subscriber_id, segment_id and segment_name.

### C4. Correlation and multicollinearity

| Feature pair | Pearson correlation |
|---|---:|
| Weekly viewing and HD viewing | 0.9788 |
| Weekly viewing and sports viewing | 0.9469 |
| Weekly viewing and channels watched | 0.9378 |
| HD viewing and sports viewing | 0.9267 |
| HD viewing and channels watched | 0.9208 |
| Sports viewing and channels watched | 0.8914 |

Five feature pairs have absolute correlation greater than 0.9.

Multicollinearity makes individual regression coefficients sensitive to small changes in training data because correlated features contain overlapping information. Regularization can improve coefficient stability without substantially reducing predictive performance.

### C5. Spend regression

The objective is to predict next_cycle_recharge_inr for subscribers who remain subscribed.

Only the 1,886 retained subscribers were used to train and evaluate the spend models because churned subscribers have no observed next-cycle recharge.

Seven numerical features were used:

- monthly_recharge_inr
- tenure_months
- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched
- support_calls_90d

An 80:20 train-test split with random_state=42 produced 1,508 training records and 378 test records.

Each regression model was fitted within a Pipeline containing StandardScaler.

Ridge and Lasso were tuned using GridSearchCV with five-fold cross-validation and R-squared scoring.

Alpha search space: [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100].

| Model | Best alpha | Mean CV R² | CV std | Test R² | MAE (INR) | RMSE (INR) |
|---|---:|---:|---:|---:|---:|---:|
| Linear Regression | — | 0.994115 | 0.000737 | 0.992995 | 20.156735 | 24.701481 |
| Ridge | 0.01 | 0.994115 | 0.000737 | 0.992995 | 20.156357 | 24.701032 |
| Lasso | 0.10 | 0.994121 | 0.000742 | 0.993025 | 20.113494 | 24.648755 |

All three models achieve approximately 0.993 test R-squared. Lasso provides marginally lower prediction errors, while the tuned Ridge model is used for the required revenue-at-risk calculation.

### C6. Regularization and feature selection

Standardized regression coefficients:

| Feature | Linear Regression | Ridge | Lasso |
|---|---:|---:|---:|
| monthly_recharge_inr | 269.901862 | 269.897828 | 269.599989 |
| tenure_months | 0.008462 | 0.008374 | 0.000000 |
| hours_watched_per_week | -5.194177 | -5.181962 | 0.000000 |
| hd_hours_per_week | 33.833358 | 33.825955 | 30.980261 |
| sports_hours_per_week | 25.160080 | 25.158235 | 23.867188 |
| channels_watched | 0.981151 | 0.980963 | 0.000000 |
| support_calls_90d | -1.025967 | -1.025946 | -0.930926 |

Lasso reduces three coefficients to exactly zero:

- tenure_months
- hours_watched_per_week
- channels_watched

Lasso's L1 penalty performs feature selection by shrinking some coefficients to zero. Ridge's L2 penalty shrinks coefficients without generally eliminating features.

### C7. Coefficient stability experiment

Five 80% subsamples of the regression training data were generated using random states 0 through 4. Each subsample contained 1,206 records.

Linear Regression and Ridge with alpha=30 were fitted independently on each subsample. The standardized coefficient of hours_watched_per_week was recorded.

| Random state | Linear Regression | Ridge (alpha=30) |
|---:|---:|---:|
| 0 | -5.731495 | 13.259816 |
| 1 | -1.712164 | 15.553740 |
| 2 | -4.838557 | 13.581189 |
| 3 | -7.736449 | 13.023673 |
| 4 | -4.733469 | 13.786055 |

| Metric | Linear Regression | Ridge |
|---|---:|---:|
| Population coefficient standard deviation | 1.945144 | 0.895522 |

Ridge reduces coefficient variability by 53.96%, demonstrating improved stability under multicollinearity.

Alpha=30 is used specifically for this stability experiment. The spend prediction model retains its cross-validation-selected alpha=0.01.

### C8. Revenue-at-risk ranking

The 480 subscribers in the Part B test set were scored using the selected churn model and the tuned Ridge spend model.

Revenue at risk = churn probability × predicted next-cycle recharge.

| Subscriber | Churn probability | Predicted recharge (INR) | Revenue at risk (INR) | Segment | Churned |
|---|---:|---:|---:|---|---:|
| TP00798 | 0.817617 | 973.55 | 796.00 | Premium | 1 |
| TP02346 | 0.727023 | 1012.06 | 735.79 | Premium | 1 |
| TP02228 | 0.582773 | 1194.10 | 695.89 | Premium | 1 |
| TP00923 | 0.531902 | 1298.76 | 690.81 | Premium | 1 |
| TP00986 | 0.704551 | 908.66 | 640.20 | At-Risk | 1 |
| TP00453 | 0.575806 | 1037.07 | 597.15 | At-Risk | 1 |
| TP00061 | 0.688686 | 866.39 | 596.67 | At-Risk | 1 |
| TP01620 | 0.653276 | 893.39 | 583.63 | At-Risk | 1 |
| TP00188 | 0.657227 | 784.09 | 515.33 | Loyal | 1 |
| TP02317 | 0.442878 | 1116.04 | 494.27 | Premium | 1 |
| TP01548 | 0.366243 | 1320.75 | 483.71 | Premium | 0 |
| TP01015 | 0.402137 | 1195.13 | 480.60 | Premium | 0 |
| TP00834 | 0.651290 | 726.82 | 473.37 | At-Risk | 1 |
| TP00447 | 0.443485 | 1059.25 | 469.76 | At-Risk | 0 |
| TP02113 | 0.745417 | 621.59 | 463.35 | Loyal | 1 |

**Priority ranking summary**

| Metric | Result |
|---|---:|
| Subscribers scored | 480 |
| Total estimated revenue at risk (INR) | 63,005.13 |
| Top 15 estimated revenue at risk (INR) | 8,716.53 |
| Actual churners in top 15 | 12 |
| Top 15 churn rate | 80.00% |
| Test-set churn rate | 21.46% |
| Churn concentration lift | 3.73x |

The top 15 contains seven Premium, six At-Risk and two Loyal subscribers.

The priority list exceeds the acceptance requirement of at least nine actual churners.

The list is built from test-set subscribers whose outcomes are already known, so it illustrates the ranking method and is not a forward-looking evaluation. Spend predictions for churned subscribers represent hypothetical recharge amounts had they remained subscribed.

### C9. Generated artifacts

- outputs/segments.csv: 2,400 subscriber segment assignments.
- outputs/retention_priority.csv: 15 subscribers ranked by revenue at risk.

All Part C acceptance criteria were satisfied.


## Part D

Implementation pending.

## Limitations and Next Steps

- The datasets are synthetic and may not reflect real-world subscriber behaviour.
- The observation window covers only six months.
- Findings are specific to the generated dataset and require validation using real-world data before production deployment.
- Subsequent stages will implement churn prediction, customer segmentation, revenue-at-risk estimation and the support copilot.