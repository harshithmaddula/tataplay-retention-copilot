import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from pathlib import Path
import joblib

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)

import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import (
    load_modelling_data,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    TARGET
)


RANDOM_STATE = 42

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"

FALSE_NEGATIVE_COST = 1200
FALSE_POSITIVE_COST = 300


def split_data(df):
    """Create stratified training, validation and test datasets."""

    train_val, test = train_test_split(
        df,
        test_size=0.20,
        stratify=df[TARGET],
        random_state=RANDOM_STATE
    )

    train, validation = train_test_split(
        train_val,
        test_size=0.25,
        stratify=train_val[TARGET],
        random_state=RANDOM_STATE
    )

    return train, validation, test


def build_preprocessor(include_leakage=False):
    """Create a fresh preprocessing transformer."""

    numeric_columns = NUMERIC_FEATURES.copy()
    categorical_columns = CATEGORICAL_FEATURES.copy()

    if include_leakage:
        numeric_columns.append(
            "next_cycle_recharge_inr"
        )

        categorical_columns.append(
            "closure_request_logged"
        )

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    return ColumnTransformer([
        (
            "num",
            numeric_pipeline,
            numeric_columns
        ),
        (
            "cat",
            categorical_pipeline,
            categorical_columns
        )
    ])


def build_model_pipeline(model, include_leakage=False):
    """Combine preprocessing and a classifier in one pipeline."""

    return Pipeline([
        (
            "preprocessor",
            build_preprocessor(include_leakage)
        ),
        (
            "model",
            model
        )
    ])


def validate_splits(train, validation, test):
    """Verify split sizes, class balance and disjoint IDs."""

    print("\n" + "=" * 70)
    print("STRATIFIED DATASET SPLIT")
    print("=" * 70)

    datasets = {
        "Training": train,
        "Validation": validation,
        "Testing": test
    }

    for name, dataset in datasets.items():

        print(f"\n{name}:")
        print(f"  Rows: {len(dataset)}")
        print(f"  Churned: {dataset[TARGET].sum()}")
        print(
            f"  Churn rate: "
            f"{dataset[TARGET].mean() * 100:.2f}%"
        )

    assert len(train) == 1440
    assert len(validation) == 480
    assert len(test) == 480

    assert train[TARGET].sum() == 308
    assert validation[TARGET].sum() == 103
    assert test[TARGET].sum() == 103

    train_ids = set(train["subscriber_id"])
    validation_ids = set(validation["subscriber_id"])
    test_ids = set(test["subscriber_id"])

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    assert len(
        train_ids | validation_ids | test_ids
    ) == 2400

    print("\n[PASS] Split sizes and class balance verified.")
    print("[PASS] No subscriber overlap between splits.")


def inspect_preprocessing(train, validation, full_data):
    """Fit preprocessing on training rows and inspect statistics."""

    print("\n" + "=" * 70)
    print("PREPROCESSING VALIDATION")
    print("=" * 70)

    X_train = train[FEATURE_COLUMNS]
    X_validation = validation[FEATURE_COLUMNS]

    preprocessor = build_preprocessor()

    # Fit exclusively on training data.
    transformed_train = preprocessor.fit_transform(
        X_train
    )

    # Validation data is transformed, never fitted.
    transformed_validation = preprocessor.transform(
        X_validation
    )

    if hasattr(transformed_train, "toarray"):
        transformed_train = transformed_train.toarray()

    if hasattr(transformed_validation, "toarray"):
        transformed_validation = (
            transformed_validation.toarray()
        )

    numeric_pipeline = (
        preprocessor.named_transformers_["num"]
    )

    imputer = numeric_pipeline.named_steps["imputer"]
    scaler = numeric_pipeline.named_steps["scaler"]

    age_index = NUMERIC_FEATURES.index("age")

    tenure_index = NUMERIC_FEATURES.index(
        "tenure_months"
    )

    median_age = imputer.statistics_[age_index]

    scaler_mean_tenure = scaler.mean_[tenure_index]

    full_mean_tenure = full_data[
        "tenure_months"
    ].mean()

    output_features = (
        preprocessor.get_feature_names_out()
    )

    print(f"\nOriginal features: {len(FEATURE_COLUMNS)}")

    print(f"Transformed features: {len(output_features)}")

    print(f"Training shape: {transformed_train.shape}")

    print(
        f"Validation shape: "
        f"{transformed_validation.shape}"
    )

    print(f"Learned median age: {median_age:.2f}")

    print(
        f"Learned mean tenure: "
        f"{scaler_mean_tenure:.2f}"
    )

    print(
        f"Full-data mean tenure: "
        f"{full_mean_tenure:.2f}"
    )

    print("\nTransformed feature names:")

    for i, name in enumerate(output_features, start=1):
        print(f"{i:02d}. {name}")

    assert np.isfinite(transformed_train).all()
    assert np.isfinite(transformed_validation).all()

    assert len(output_features) == 31
    assert median_age == 38.0
    assert round(scaler_mean_tenure, 2) == 22.65
    assert round(full_mean_tenure, 2) == 22.46

    print("\n[PASS] Preprocessing statistics verified.")
    print("[PASS] No missing or infinite transformed values.")
    print("[PASS] Preprocessing fitted only on training data.")

    return preprocessor


def run_leakage_experiment(train, validation):
    """Compare Random Forest with and without future information."""

    print("\n" + "=" * 70)
    print("DATA LEAKAGE EXPERIMENT")
    print("=" * 70)

    results = []

    for include_leakage in [True, False]:

        columns = FEATURE_COLUMNS.copy()

        if include_leakage:
            columns += LEAKAGE_COLUMNS

        X_train = train[columns]
        y_train = train[TARGET]

        X_validation = validation[columns]
        y_validation = validation[TARGET]

        pipeline = build_model_pipeline(
            RandomForestClassifier(
                n_estimators=100,
                random_state=RANDOM_STATE
            ),
            include_leakage=include_leakage
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_validation)

        results.append({
            "experiment": (
                "With leakage"
                if include_leakage
                else "Without leakage"
            ),
            "input_features": len(columns),
            "accuracy": accuracy_score(
                y_validation, predictions
            ),
            "f1": f1_score(
                y_validation, predictions,
                zero_division=0
            )
        })

    results_df = pd.DataFrame(results)

    print(results_df.round(4).to_string(index=False))

    accuracy_difference = (
        results_df.loc[0, "accuracy"]
        - results_df.loc[1, "accuracy"]
    )

    f1_difference = (
        results_df.loc[0, "f1"]
        - results_df.loc[1, "f1"]
    )

    print(
        f"\nArtificial accuracy improvement: "
        f"{accuracy_difference:.4f}"
    )

    print(
        f"Artificial F1 improvement: "
        f"{f1_difference:.4f}"
    )

    assert results_df.loc[0, "accuracy"] > (
        results_df.loc[1, "accuracy"]
    )

    assert results_df.loc[0, "f1"] > (
        results_df.loc[1, "f1"]
    )

    print("\n[PASS] Impact of data leakage demonstrated.")
    print("[PASS] Future information excluded from clean model.")

    return results_df


def classification_metrics(y_true, y_pred):
    """Calculate binary classification metrics."""

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        )
    }


def run_baseline_models(train, validation):
    """Evaluate baseline and untuned classification models."""

    print("\n" + "=" * 70)
    print("BASELINE AND CLASSIFICATION MODELS")
    print("=" * 70)

    X_train = train[FEATURE_COLUMNS]
    y_train = train[TARGET]

    X_validation = validation[FEATURE_COLUMNS]
    y_validation = validation[TARGET]

    results = []
    trained_models = {}

    # Majority-class baseline: predict every subscriber stays.
    baseline_predictions = np.zeros(
        len(y_validation),
        dtype=int
    )

    baseline_metrics = classification_metrics(
        y_validation,
        baseline_predictions
    )

    results.append({
        "model": "Majority Baseline",
        "train_accuracy": (y_train == 0).mean(),
        **baseline_metrics
    })

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE
        )
    }

    for model_name, model in models.items():

        pipeline = build_model_pipeline(model)

        pipeline.fit(X_train, y_train)

        train_predictions = pipeline.predict(X_train)

        validation_predictions = pipeline.predict(
            X_validation
        )

        metrics = classification_metrics(
            y_validation,
            validation_predictions
        )

        results.append({
            "model": model_name,
            "train_accuracy": accuracy_score(
                y_train,
                train_predictions
            ),
            **metrics
        })

        trained_models[model_name] = pipeline

        print(f"\n{model_name} confusion matrix:")

        print(
            confusion_matrix(
                y_validation,
                validation_predictions,
                labels=[0, 1]
            )
        )

    results_df = pd.DataFrame(results)

    print("\nModel performance comparison:")
    print(results_df.round(4).to_string(index=False))

    assert round(
        baseline_metrics["accuracy"], 3
    ) == 0.785

    assert baseline_metrics["f1"] == 0.0

    print("\n[PASS] Majority baseline verified.")
    print("[PASS] All classifiers trained successfully.")
    print("[PASS] Test set remains unused.")

    return results_df, trained_models


def run_tree_depth_experiment(train, validation):
    """Measure overfitting across decision tree depths."""

    print("\n" + "=" * 70)
    print("DECISION TREE DEPTH EXPERIMENT")
    print("=" * 70)

    X_train = train[FEATURE_COLUMNS]
    y_train = train[TARGET]

    X_validation = validation[FEATURE_COLUMNS]
    y_validation = validation[TARGET]

    results = []

    for depth in range(1, 11):

        pipeline = build_model_pipeline(
            DecisionTreeClassifier(
                max_depth=depth,
                random_state=RANDOM_STATE
            )
        )

        pipeline.fit(X_train, y_train)

        train_predictions = pipeline.predict(X_train)

        validation_predictions = pipeline.predict(
            X_validation
        )

        train_accuracy = accuracy_score(
            y_train,
            train_predictions
        )

        validation_accuracy = accuracy_score(
            y_validation,
            validation_predictions
        )

        validation_f1 = f1_score(
            y_validation,
            validation_predictions,
            zero_division=0
        )

        results.append({
            "max_depth": depth,
            "train_accuracy": train_accuracy,
            "validation_accuracy": validation_accuracy,
            "validation_f1": validation_f1,
            "accuracy_gap": (
                train_accuracy - validation_accuracy
            )
        })

    results_df = pd.DataFrame(results)

    print(results_df.round(4).to_string(index=False))

    best_index = results_df[
        "validation_f1"
    ].idxmax()

    best_result = results_df.loc[best_index]

    print(
        f"\nBest max_depth: "
        f"{int(best_result['max_depth'])}"
    )

    print(
        f"Best validation F1: "
        f"{best_result['validation_f1']:.4f}"
    )

    print(
        f"Training accuracy at depth 1: "
        f"{results_df.iloc[0]['train_accuracy']:.4f}"
    )

    print(
        f"Training accuracy at depth 10: "
        f"{results_df.iloc[-1]['train_accuracy']:.4f}"
    )

    print("\n[PASS] All 10 tree depths evaluated.")

    return results_df


def tune_models(train):
    """Tune Logistic Regression and Random Forest using training data."""

    print("\n" + "=" * 70)
    print("HYPERPARAMETER TUNING")
    print("=" * 70)

    X_train = train[FEATURE_COLUMNS]
    y_train = train[TARGET]

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    configurations = {
        "Logistic Regression": {
            "model": LogisticRegression(
                max_iter=1000
            ),
            "param_grid": {
                "model__C": [
                    0.01, 0.1, 1, 10, 100
                ]
            }
        },

        "Random Forest": {
            "model": RandomForestClassifier(
                random_state=RANDOM_STATE
            ),
            "param_grid": {
                "model__n_estimators": [
                    50, 100, 150
                ],
                "model__max_depth": [
                    3, 4, 5, 6, 8
                ],
                "model__max_features": [
                    3, 4, 5
                ]
            }
        }
    }

    tuned_models = {}
    results = []

    for name, config in configurations.items():

        print("\n" + "-" * 70)
        print(f"Tuning {name}")
        print("-" * 70)

        pipeline = build_model_pipeline(
            config["model"]
        )

        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=config["param_grid"],
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            verbose=1,
            refit=True,
            error_score="raise"
        )

        grid.fit(X_train, y_train)

        best_index = grid.best_index_

        best_mean = grid.best_score_

        best_std = grid.cv_results_[
            "std_test_score"
        ][best_index]

        combinations = len(
            grid.cv_results_["params"]
        )

        cv_fits = combinations * cv.n_splits

        print(f"\nBest parameters: {grid.best_params_}")
        print(f"Parameter combinations: {combinations}")
        print(f"Cross-validation fits: {cv_fits}")
        print(f"Best mean CV F1: {best_mean:.4f}")
        print(f"CV F1 standard deviation: {best_std:.4f}")

        cv_results = pd.DataFrame(
            grid.cv_results_
        )

        print("\nTop five configurations:")

        print(
            cv_results[
                [
                    "params",
                    "mean_test_score",
                    "std_test_score",
                    "rank_test_score"
                ]
            ]
            .sort_values("rank_test_score")
            .head(5)
            .to_string(index=False)
        )

        tuned_models[name] = grid.best_estimator_

        results.append({
            "model": name,
            "combinations": combinations,
            "cv_fits": cv_fits,
            "best_cv_f1": best_mean,
            "cv_std": best_std,
            "best_parameters": grid.best_params_
        })

    results_df = pd.DataFrame(results)

    print("\nHyperparameter tuning summary:")

    print(
        results_df.round(4).to_string(index=False)
    )

    assert results_df["combinations"].sum() == 50
    assert results_df["cv_fits"].sum() == 250

    print("\n[PASS] All 250 cross-validation fits completed.")
    print("[PASS] Grid searches used training rows only.")

    return tuned_models, results_df


def calculate_business_cost(y_true, y_pred):
    """Calculate retention cost from classification errors."""

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    cost = (
        FALSE_NEGATIVE_COST * fn
        + FALSE_POSITIVE_COST * fp
    )

    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "cost": int(cost)
    }


def optimize_thresholds(tuned_models, validation):
    """Select each model's cheapest validation threshold."""

    print("\n" + "=" * 70)
    print("COST-SENSITIVE THRESHOLD OPTIMIZATION")
    print("=" * 70)

    X_validation = validation[FEATURE_COLUMNS]
    y_validation = validation[TARGET]

    thresholds = [
        i / 100
        for i in range(10, 91, 5)
    ]

    assert len(thresholds) == 17

    selected_thresholds = {}
    summaries = []

    for name, pipeline in tuned_models.items():

        print("\n" + "-" * 70)
        print(name)
        print("-" * 70)

        probabilities = pipeline.predict_proba(
            X_validation
        )[:, 1]

        records = []

        for threshold in thresholds:

            predictions = (
                probabilities >= threshold
            ).astype(int)

            cost_metrics = calculate_business_cost(
                y_validation,
                predictions
            )

            metrics = classification_metrics(
                y_validation,
                predictions
            )

            records.append({
                "threshold": threshold,
                **cost_metrics,
                **metrics
            })

        threshold_results = pd.DataFrame(records)

        print(
            threshold_results.round(4)
            .to_string(index=False)
        )

        # Primary criterion: minimum business cost.
        # Tie-break: higher recall, then lower threshold.
        best = (
            threshold_results
            .sort_values(
                ["cost", "recall", "threshold"],
                ascending=[True, False, True]
            )
            .iloc[0]
        )

        best_threshold = float(best["threshold"])
        best_cost = int(best["cost"])

        assert best_cost == threshold_results[
            "cost"
        ].min()

        selected_thresholds[name] = best_threshold

        summaries.append({
            "model": name,
            "threshold": best_threshold,
            "validation_cost": best_cost,
            "validation_f1": best["f1"],
            "validation_recall": best["recall"]
        })

        print(f"\nSelected threshold: {best_threshold:.2f}")
        print(f"Minimum validation cost: INR {best_cost:,}")

    summary_df = pd.DataFrame(summaries)

    print("\nValidation threshold summary:")

    print(
        summary_df.round(4).to_string(index=False)
    )

    # Select the final model BEFORE test evaluation.
    selected = (
        summary_df
        .sort_values(
            ["validation_cost", "validation_f1"],
            ascending=[True, False]
        )
        .iloc[0]
    )

    selected_name = selected["model"]

    print(f"\nSelected final model: {selected_name}")

    print(
        f"Selected threshold: "
        f"{selected['threshold']:.2f}"
    )

    print(
        f"Selected validation cost: "
        f"INR {int(selected['validation_cost']):,}"
    )

    print("\n[PASS] Thresholds selected using validation data.")
    print("[PASS] Final model selected before test evaluation.")

    return (
        selected_thresholds,
        summary_df,
        selected_name
    )


def evaluate_test_models(
    tuned_models,
    selected_thresholds,
    selected_name,
    test
):
    """Evaluate frozen models and thresholds on held-out test data."""

    print("\n" + "=" * 70)
    print("FINAL HELD-OUT TEST EVALUATION")
    print("=" * 70)

    X_test = test[FEATURE_COLUMNS]
    y_test = test[TARGET]

    no_action_cost = int(
        (y_test == 1).sum() * FALSE_NEGATIVE_COST
    )

    offer_everybody_cost = int(
        (y_test == 0).sum() * FALSE_POSITIVE_COST
    )

    print(f"No-action cost: INR {no_action_cost:,}")

    print(
        f"Offer-everybody cost: "
        f"INR {offer_everybody_cost:,}"
    )

    results = []

    for name, pipeline in tuned_models.items():

        threshold = selected_thresholds[name]

        probabilities = pipeline.predict_proba(
            X_test
        )[:, 1]

        predictions = (
            probabilities >= threshold
        ).astype(int)

        metrics = classification_metrics(
            y_test,
            predictions
        )

        cost_metrics = calculate_business_cost(
            y_test,
            predictions
        )

        savings = (
            1 - cost_metrics["cost"] / no_action_cost
        ) * 100

        results.append({
            "model": name,
            "threshold": threshold,
            **cost_metrics,
            **metrics,
            "savings_pct": savings
        })

    results_df = pd.DataFrame(results)

    print("\nFinal test results:")

    print(
        results_df.round(4).to_string(index=False)
    )

    selected_result = (
        results_df
        .set_index("model")
        .loc[selected_name]
    )

    max_allowed_cost = no_action_cost * 0.60

    print("\n" + "-" * 70)
    print("SELECTED MODEL ACCEPTANCE CRITERIA")
    print("-" * 70)

    checks = {
        "Test cost <= 60% of no-action cost": (
            selected_result["cost"] <= max_allowed_cost
        ),
        "Test recall >= 0.55": (
            selected_result["recall"] >= 0.55
        ),
        "Test F1 >= 0.50": (
            selected_result["f1"] >= 0.50
        )
    }

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    print(f"\nFinal model: {selected_name}")

    print(
        f"Test cost: "
        f"INR {int(selected_result['cost']):,}"
    )

    print(
        f"Test recall: "
        f"{selected_result['recall']:.4f}"
    )

    print(
        f"Test F1: "
        f"{selected_result['f1']:.4f}"
    )

    print(
        f"Cost savings: "
        f"{selected_result['savings_pct']:.2f}%"
    )

    if not all(checks.values()):
        raise AssertionError(
            "Selected model did not meet acceptance criteria. "
            "Do not tune using the test set."
        )

    print("\n[PASS] All three test acceptance criteria met.")

    return results_df


def explain_models(tuned_models):
    """Inspect Random Forest importance and logistic coefficients."""

    print("\n" + "=" * 70)
    print("MODEL EXPLAINABILITY")
    print("=" * 70)

    # Random Forest feature importance
    rf_pipeline = tuned_models["Random Forest"]

    rf_feature_names = (
        rf_pipeline.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    rf_model = rf_pipeline.named_steps["model"]

    importance_df = pd.DataFrame({
        "feature": rf_feature_names,
        "importance": rf_model.feature_importances_
    }).sort_values(
        "importance",
        ascending=False
    )

    print("\nRandom Forest: Top five important features")

    print(
        importance_df.head(5)
        .round(4)
        .to_string(index=False)
    )

    # Logistic Regression coefficients
    lr_pipeline = tuned_models[
        "Logistic Regression"
    ]

    lr_feature_names = (
        lr_pipeline.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    lr_model = lr_pipeline.named_steps["model"]

    coefficients_df = pd.DataFrame({
        "feature": lr_feature_names,
        "coefficient": lr_model.coef_[0]
    })

    selected_features = [
        "num__support_calls_90d",
        "num__tenure_months",
        "num__n_failed_6m"
    ]

    selected_coefficients = coefficients_df.loc[
        coefficients_df["feature"].isin(
            selected_features
        )
    ].copy()

    selected_coefficients["direction"] = np.where(
        selected_coefficients["coefficient"] > 0,
        "Positive",
        np.where(
            selected_coefficients["coefficient"] < 0,
            "Negative",
            "Zero"
        )
    )

    print("\nLogistic Regression coefficient interpretation:")

    print(
        selected_coefficients
        .round(4)
        .to_string(index=False)
    )

    return importance_df, selected_coefficients


def save_model_and_scores(
    tuned_models,
    selected_thresholds,
    selected_name,
    test
):
    """Persist the selected pipeline and generate Part C test scores."""

    print("\n" + "=" * 70)
    print("MODEL SERIALIZATION AND TEST SCORES")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    selected_pipeline = tuned_models[selected_name]

    threshold = selected_thresholds[selected_name]

    X_test = test[FEATURE_COLUMNS]

    original_probabilities = (
        selected_pipeline.predict_proba(X_test)[:, 1]
    )

    original_predictions = (
        original_probabilities >= threshold
    ).astype(int)

    # Store threshold metadata without changing pipeline behaviour.
    selected_pipeline.alert_threshold_ = threshold
    selected_pipeline.selected_model_name_ = selected_name

    model_path = OUTPUT_DIR / "churn_model.joblib"

    joblib.dump(
        selected_pipeline,
        model_path
    )

    reloaded_pipeline = joblib.load(
        model_path
    )

    reloaded_probabilities = (
        reloaded_pipeline.predict_proba(X_test)[:, 1]
    )

    reloaded_predictions = (
        reloaded_probabilities
        >= reloaded_pipeline.alert_threshold_
    ).astype(int)

    # Confirm exact reproducibility.
    np.testing.assert_array_equal(
        original_probabilities,
        reloaded_probabilities
    )

    np.testing.assert_array_equal(
        original_predictions,
        reloaded_predictions
    )

    print("[PASS] Reloaded probabilities match exactly.")
    print("[PASS] Reloaded threshold predictions match exactly.")

    scores = pd.DataFrame({
        "subscriber_id": test[
            "subscriber_id"
        ].to_numpy(),

        "churn_probability": original_probabilities,

        "churned": test[
            TARGET
        ].to_numpy()
    })

    assert len(scores) == 480

    assert scores["subscriber_id"].is_unique

    assert scores["churn_probability"].between(
        0, 1
    ).all()

    assert scores["churned"].sum() == 103

    assert scores.columns.tolist() == [
        "subscriber_id",
        "churn_probability",
        "churned"
    ]

    scores_path = OUTPUT_DIR / "test_scores.csv"

    scores.to_csv(
        scores_path,
        index=False
    )

    print(f"\nSelected model: {selected_name}")
    print(f"Alert threshold: {threshold:.2f}")

    print(f"\nModel saved: {model_path}")
    print(f"Test scores saved: {scores_path}")

    print(f"\nTest score rows: {len(scores)}")

    print("\nFirst five test scores:")

    print(
        scores.head().to_string(index=False)
    )

    print("\n[PASS] Model serialization successful.")
    print("[PASS] Test score schema verified.")
    print("[PASS] Outputs ready for Parts C and D.")

    return scores




def main():
    """Execute the complete Part B churn prediction pipeline."""

    # Step 1: Load modelling data.
    df = load_modelling_data()

    # Step 2: Create stratified splits.
    train, validation, test = split_data(df)

    validate_splits(
        train,
        validation,
        test
    )

    # Step 3: Verify preprocessing.
    inspect_preprocessing(
        train,
        validation,
        df
    )

    # Step 4: Demonstrate data leakage.
    leakage_results = run_leakage_experiment(
        train,
        validation
    )

    # Step 5: Baseline model comparison.
    baseline_results, baseline_models = (
        run_baseline_models(
            train,
            validation
        )
    )

    # Step 6: Decision Tree overfitting analysis.
    depth_results = run_tree_depth_experiment(
        train,
        validation
    )

    # Step 7: Hyperparameter tuning.
    tuned_models, tuning_results = tune_models(
        train
    )

    # Step 8: Select thresholds and final model.
    (
        selected_thresholds,
        threshold_results,
        selected_name
    ) = optimize_thresholds(
        tuned_models,
        validation
    )

    # Step 9: Evaluate frozen models on test data.
    test_results = evaluate_test_models(
        tuned_models,
        selected_thresholds,
        selected_name,
        test
    )

    # Step 10: Explain model behaviour.
    importance_df, coefficients_df = explain_models(
        tuned_models
    )

    # Step 11: Save model and test scores.
    scores = save_model_and_scores(
        tuned_models,
        selected_thresholds,
        selected_name,
        test
    )

    print("\n" + "=" * 70)
    print("SUCCESS: PART B COMPLETED")
    print("=" * 70)

    print("Feature engineering: Completed")
    print("Dataset splitting: Completed")
    print("Preprocessing: Completed")
    print("Data leakage experiment: Completed")
    print("Baseline comparison: Completed")
    print("Decision Tree depth sweep: Completed")
    print("Hyperparameter tuning: Completed")
    print("Threshold optimization: Completed")
    print("Final test evaluation: Completed")
    print("Model explainability: Completed")
    print("Model serialization: Completed")
    print("Test score generation: Completed")

    print("\nSelected model:", selected_name)

    print(
        "Selected threshold:",
        selected_thresholds[selected_name]
    )

    print("\nRequired artifacts:")
    print("outputs/churn_model.joblib")
    print("outputs/test_scores.csv")


if __name__ == "__main__":
    main()
