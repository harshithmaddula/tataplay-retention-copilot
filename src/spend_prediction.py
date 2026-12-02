
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    root_mean_squared_error
)


ROOT = Path(__file__).resolve().parents[1]

CLEAN_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "outputs"

RANDOM_STATE = 42

TARGET = "next_cycle_recharge_inr"

SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

CORRELATION_FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

ALPHAS = [
    0.001, 0.01, 0.1, 0.5, 1,
    2, 3, 10, 30, 100
]


def print_section(title):
    """Print a formatted section heading."""

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def correlation_analysis(subscribers):
    """Identify strongly correlated viewing features."""

    print_section("CORRELATION AND MULTICOLLINEARITY")

    correlation = subscribers[
        CORRELATION_FEATURES
    ].corr()

    print("\nCorrelation matrix:")
    print(correlation.round(4).to_string())

    pairs = []

    for feature_a, feature_b in combinations(
        CORRELATION_FEATURES, 2
    ):

        value = correlation.loc[
            feature_a, feature_b
        ]

        if abs(value) > 0.9:

            pairs.append({
                "feature_1": feature_a,
                "feature_2": feature_b,
                "correlation": value
            })

    strong_pairs = pd.DataFrame(pairs)

    print("\nPairs with absolute correlation > 0.9:")

    print(
        strong_pairs.round(4)
        .to_string(index=False)
    )

    print(
        f"\nStrongly correlated pairs: "
        f"{len(strong_pairs)}"
    )

    assert len(strong_pairs) == 5

    print(
        "\n[PASS] Five strongly correlated "
        "feature pairs identified."
    )

    return correlation, strong_pairs


def prepare_spend_data(subscribers):
    """Prepare retained subscribers for spend regression."""

    print_section("SPEND MODEL DATA PREPARATION")

    retained = subscribers.loc[
        subscribers["churned"] == 0
    ].copy()

    assert len(retained) == 1886
    assert retained[TARGET].notna().all()

    X = retained[SPEND_FEATURES]
    y = retained[TARGET]

    assert X.notna().all().all()

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=RANDOM_STATE
        )
    )

    print(f"Total subscribers: {len(subscribers)}")
    print(f"Retained subscribers: {len(retained)}")
    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows: {len(X_test)}")
    print(f"Input features: {len(SPEND_FEATURES)}")
    print(f"Target: {TARGET}")

    assert len(X_train) == 1508
    assert len(X_test) == 378

    assert set(X_train.index).isdisjoint(
        X_test.index
    )

    print("\n[PASS] Spend regression split verified.")
    print("[PASS] Churned subscribers excluded from training.")

    return X_train, X_test, y_train, y_test


def make_pipeline(model):
    """Create a regression pipeline with standardization."""

    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])


def train_spend_models(
    X_train,
    X_test,
    y_train,
    y_test
):
    """Train and evaluate Linear, Ridge and Lasso regression."""

    print_section("SPEND REGRESSION MODEL TRAINING")

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(),
        "Lasso": Lasso(max_iter=10000)
    }

    fitted_models = {}
    results = []

    for name, estimator in models.items():

        print("\n" + "-" * 70)
        print(f"Training {name}")
        print("-" * 70)

        pipeline = make_pipeline(estimator)

        if name == "Linear Regression":

            cv_scores = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=5,
                scoring="r2"
            )

            pipeline.fit(X_train, y_train)

            best_model = pipeline
            best_alpha = None

            cv_r2 = cv_scores.mean()
            cv_std = cv_scores.std()

        else:

            search = GridSearchCV(
                estimator=pipeline,
                param_grid={
                    "model__alpha": ALPHAS
                },
                cv=5,
                scoring="r2",
                n_jobs=-1,
                refit=True,
                verbose=1
            )

            search.fit(X_train, y_train)

            best_model = search.best_estimator_

            best_alpha = search.best_params_[
                "model__alpha"
            ]

            cv_r2 = search.best_score_

            cv_std = search.cv_results_[
                "std_test_score"
            ][search.best_index_]

            print(f"\nBest alpha: {best_alpha}")

            grid_results = pd.DataFrame(
                search.cv_results_
            )

            print("\nAlpha search results:")

            print(
                grid_results[[
                    "param_model__alpha",
                    "mean_test_score",
                    "std_test_score",
                    "rank_test_score"
                ]]
                .sort_values("rank_test_score")
                .round(6)
                .to_string(index=False)
            )

        predictions = best_model.predict(X_test)

        results.append({
            "model": name,
            "best_alpha": best_alpha,
            "cv_r2": cv_r2,
            "cv_std": cv_std,
            "test_r2": r2_score(
                y_test, predictions
            ),
            "mae": mean_absolute_error(
                y_test, predictions
            ),
            "rmse": root_mean_squared_error(
                y_test, predictions
            )
        })

        fitted_models[name] = best_model

    results_df = pd.DataFrame(results)

    print_section("REGRESSION MODEL COMPARISON")

    print(
        results_df.round(6)
        .to_string(index=False)
    )

    assert len(results_df) == 3

    assert (
        results_df["test_r2"] >= 0.98
    ).all()

    print("\n[PASS] All three regression models trained.")
    print("[PASS] High test R-squared verified.")
    print("[PASS] Alpha tuning used training data only.")

    return fitted_models, results_df


def coefficient_analysis(fitted_models):
    """Compare standardized regression coefficients."""

    print_section("REGRESSION COEFFICIENT ANALYSIS")

    coefficients = pd.DataFrame({
        "feature": SPEND_FEATURES
    })

    for name, pipeline in fitted_models.items():

        coefficients[name] = (
            pipeline.named_steps["model"].coef_
        )

    print(
        coefficients.round(6)
        .to_string(index=False)
    )

    zero_features = coefficients.loc[
        coefficients["Lasso"] == 0,
        "feature"
    ].tolist()

    print("\nFeatures removed by Lasso:")

    for feature in zero_features:
        print(f" - {feature}")

    print(
        f"\nNumber of exactly zero coefficients: "
        f"{len(zero_features)}"
    )

    expected_zero_features = {
        "tenure_months",
        "hours_watched_per_week",
        "channels_watched"
    }

    if set(zero_features) == expected_zero_features:

        print(
            "[PASS] Lasso zero coefficients "
            "match the reference."
        )

    else:

        print(
            "[CHECK] Lasso coefficients differ "
            "from the reference. Review results."
        )

    return coefficients, zero_features


def stability_experiment(X_train, y_train):
    """Measure coefficient variation over five subsamples."""

    print_section("COEFFICIENT STABILITY EXPERIMENT")

    feature_index = SPEND_FEATURES.index(
        "hours_watched_per_week"
    )

    results = []

    for seed in range(5):

        X_sample = X_train.sample(
            frac=0.8,
            random_state=seed
        )

        y_sample = y_train.loc[
            X_sample.index
        ]

        linear = make_pipeline(
            LinearRegression()
        )

        ridge = make_pipeline(
            Ridge(alpha=30)
        )

        linear.fit(X_sample, y_sample)
        ridge.fit(X_sample, y_sample)

        linear_coef = (
            linear.named_steps["model"]
            .coef_[feature_index]
        )

        ridge_coef = (
            ridge.named_steps["model"]
            .coef_[feature_index]
        )

        results.append({
            "random_state": seed,
            "sample_rows": len(X_sample),
            "linear_coefficient": linear_coef,
            "ridge_coefficient": ridge_coef
        })

    stability = pd.DataFrame(results)

    print("\nCoefficient values across five fits:")

    print(
        stability.round(6)
        .to_string(index=False)
    )

    linear_std = np.std(
        stability["linear_coefficient"],
        ddof=0
    )

    ridge_std = np.std(
        stability["ridge_coefficient"],
        ddof=0
    )

    reduction = (
        1 - ridge_std / linear_std
    ) * 100

    print("\nPopulation standard deviation:")

    print(
        f"Linear Regression: {linear_std:.6f}"
    )

    print(
        f"Ridge (alpha=30): {ridge_std:.6f}"
    )

    print(
        f"Coefficient variability reduction: "
        f"{reduction:.2f}%"
    )

    assert ridge_std < linear_std

    print(
        "\n[PASS] Ridge demonstrates "
        "greater coefficient stability."
    )

    return stability, linear_std, ridge_std


def calculate_revenue_at_risk(
    subscribers,
    ridge_model
):
    """Rank Part B test subscribers by expected revenue at risk."""

    print_section("REVENUE AT RISK")

    test_scores = pd.read_csv(
        OUTPUT_DIR / "test_scores.csv"
    )

    segments = pd.read_csv(
        OUTPUT_DIR / "segments.csv"
    )

    assert len(test_scores) == 480
    assert test_scores["subscriber_id"].is_unique

    assert len(segments) == 2400
    assert segments["subscriber_id"].is_unique

    assert test_scores[
        "churn_probability"
    ].between(0, 1).all()

    # Join only the features needed for spend prediction.
    subscriber_features = subscribers[
        ["subscriber_id"] + SPEND_FEATURES
    ]

    scored = test_scores.merge(
        subscriber_features,
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    scored = scored.merge(
        segments[[
            "subscriber_id",
            "segment_name"
        ]],
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    assert len(scored) == 480

    assert scored[
        SPEND_FEATURES
    ].notna().all().all()

    assert scored["segment_name"].notna().all()

    # Predict spend for all 480 Part B test subscribers,
    # including subscribers who actually churned.
    scored["predicted_next_recharge_inr"] = (
        ridge_model.predict(
            scored[SPEND_FEATURES]
        )
    )

    assert np.isfinite(
        scored["predicted_next_recharge_inr"]
    ).all()

    assert (
        scored["predicted_next_recharge_inr"] >= 0
    ).all()

    scored["revenue_at_risk_inr"] = (
        scored["churn_probability"]
        * scored["predicted_next_recharge_inr"]
    )

    output_columns = [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]

    priority = (
        scored
        .sort_values(
            ["revenue_at_risk_inr", "subscriber_id"],
            ascending=[False, True]
        )
        .head(15)[output_columns]
        .reset_index(drop=True)
    )

    total_risk = priority[
        "revenue_at_risk_inr"
    ].sum()

    actual_churned = int(
        priority["churned"].sum()
    )

    priority_churn_rate = (
        actual_churned / len(priority)
    )

    base_churn_rate = (
        test_scores["churned"].mean()
    )

    print("\nTop 15 retention priorities:")

    print(
        priority.round({
            "churn_probability": 6,
            "predicted_next_recharge_inr": 2,
            "revenue_at_risk_inr": 2
        }).to_string(index=False)
    )

    print(
        f"\nTotal scored subscribers: {len(scored)}"
    )

    print(
        f"Total revenue at risk across all 480: "
        f"INR {scored['revenue_at_risk_inr'].sum():,.2f}"
    )

    print(
        f"Top 15 revenue at risk: "
        f"INR {total_risk:,.2f}"
    )

    print(
        f"Actually churned among top 15: "
        f"{actual_churned}/15"
    )

    print(
        f"Top 15 churn rate: "
        f"{priority_churn_rate:.2%}"
    )

    print(
        f"Test-set base churn rate: "
        f"{base_churn_rate:.2%}"
    )

    print(
        f"Churn concentration lift: "
        f"{priority_churn_rate / base_churn_rate:.2f}x"
    )

    print("\nPriority list segment distribution:")

    print(
        priority["segment_name"]
        .value_counts()
        .to_string()
    )

    assert len(priority) == 15
    assert priority["subscriber_id"].is_unique

    assert priority[
        "revenue_at_risk_inr"
    ].is_monotonic_decreasing

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "retention_priority.csv"
    )

    # Preserve full probability precision for Part D.
    priority.to_csv(
        output_path,
        index=False
    )

    print(f"\nSaved: {output_path}")

    print("[PASS] Priority list schema verified.")

    assert actual_churned >= 9, (
        "Priority list must contain at least "
        "nine actual churners."
    )

    print(
        "[PASS] At least nine of the top "
        "15 subscribers actually churned."
    )

    print(
        "\nLimitation: This retrospective priority list "
        "uses subscribers with known outcomes. "
        "It illustrates the ranking method and is "
        "not a forward-looking evaluation."
    )

    return priority


def main():
    """Execute spend prediction and revenue-at-risk ranking."""

    subscribers = pd.read_csv(
        CLEAN_DIR / "subscribers.csv"
    )

    assert len(subscribers) == 2400

    correlation_analysis(subscribers)

    X_train, X_test, y_train, y_test = (
        prepare_spend_data(subscribers)
    )

    fitted_models, results = train_spend_models(
        X_train,
        X_test,
        y_train,
        y_test
    )

    coefficient_analysis(fitted_models)

    stability_experiment(
        X_train,
        y_train
    )

    calculate_revenue_at_risk(
        subscribers,
        fitted_models["Ridge"]
    )

    print_section("SUCCESS: PART C COMPLETED")

    print("K-means segmentation: Completed")
    print("Customer profiling: Completed")
    print("Manual centroid assignment: Completed")
    print("Correlation analysis: Completed")
    print("Linear Regression: Completed")
    print("Ridge Regression: Completed")
    print("Lasso Regression: Completed")
    print("Hyperparameter tuning: Completed")
    print("Coefficient stability: Completed")
    print("Revenue-at-risk ranking: Completed")

    print("\nRequired artifacts:")
    print("outputs/segments.csv")
    print("outputs/retention_priority.csv")


if __name__ == "__main__":
    main()
