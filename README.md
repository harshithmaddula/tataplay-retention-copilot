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

Implementation pending.

## Part D

Implementation pending.

## Limitations and Next Steps

- The datasets are synthetic and may not reflect real-world subscriber behaviour.
- The observation window covers only six months.
- Findings are specific to the generated dataset and require validation using real-world data before production deployment.
- Subsequent stages will implement churn prediction, customer segmentation, revenue-at-risk estimation and the support copilot.